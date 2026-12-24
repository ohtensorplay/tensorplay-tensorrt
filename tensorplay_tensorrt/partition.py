"""DAG-aware cycle-free graph partitioner for mixed TRT + eager execution.

Upgrades beyond naive linear segmenting:
- **Cycle-free cross-branch merging**: independent TRT-supported branches are
  merged into a single TensorRT engine even when an unsupported node appears
  between them in the raw graph order, provided merging introduces no
  dependency cycle (verified by ancestor/descendant reachability).
- **``min_block_size`` filtering**: tiny TRT islands smaller than
  ``settings.min_block_size`` stay on eager to avoid launch-boundary overhead.
- **Structured ``explain()``** report detailing every segment, engine size,
  node count, cache hit status, and fallback op names.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, Callable

from .conversion._converter_registry import CONVERTERS, target_name
from .runtime import build_engine
from .runtime.runner import Runner

__all__ = ["PartitionedRunner", "partition_and_compile"]

log = logging.getLogger(__name__)


def _iter_node_refs(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple)):
        out: list[Any] = []
        for item in value:
            out.extend(_iter_node_refs(item))
        return out
    if hasattr(value, "op") and hasattr(value, "name"):
        return [value]
    return []


def _map_node_refs(value: Any, fn: Callable[[Any], Any]) -> Any:
    if isinstance(value, list):
        return [_map_node_refs(item, fn) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_node_refs(item, fn) for item in value)
    if hasattr(value, "op") and hasattr(value, "name"):
        return fn(value)
    return value


def _is_trt_supported(node: Any, stax_ops: frozenset[str] = frozenset()) -> bool:
    if node.op not in ("call_function", "call_method"):
        return False
    op_name = target_name(node)
    if op_name in stax_ops:
        return False
    return op_name in CONVERTERS


def _exec_node(node: Any, env: dict[str, Any]) -> Any:
    resolve = lambda n: env[n.name]
    args = [_map_node_refs(a, resolve) for a in node.args]
    kwargs = {k: _map_node_refs(v, resolve) for k, v in node.kwargs.items()}
    if node.op == "call_method":
        return getattr(args[0], str(node.target))(*args[1:], **kwargs)
    return node.target(*args, **kwargs)


@dataclass
class _TrtStep:
    input_names: list[str]
    output_names: list[str]
    runner: Runner
    node_names: list[str]


@dataclass
class _FallbackStep:
    nodes: list[Any]
    compiled_fn: Callable[..., Any] | None = None
    input_names: list[str] | None = None
    output_names: list[str] | None = None
    backend_name: str = "eager"


class PartitionedRunner:
    """Executes a graph split across cycle-free TRT engines and eager ops."""

    def __init__(
        self,
        placeholder_names: list[str],
        output_spec: Any,
        steps: list[_TrtStep | _FallbackStep],
        stats: dict[str, int],
    ) -> None:
        self._placeholder_names = placeholder_names
        self._output_spec = output_spec
        self._steps = steps
        self.stats = stats
        self._tensorplay_codegen = "tensorrt_partitioned"

    def explain(self) -> dict[str, Any]:
        """Return a structured breakdown of TRT engines and fallback nodes."""

        segments = []
        for idx, step in enumerate(self._steps):
            if isinstance(step, _FallbackStep):
                segments.append(
                    {
                        "index": idx,
                        "kind": f"fallback:{step.backend_name}",
                        "num_nodes": len(step.nodes),
                        "ops": [target_name(n) for n in step.nodes],
                        "nodes": [n.name for n in step.nodes],
                    }
                )
            else:
                segments.append(
                    {
                        "index": idx,
                        "kind": "tensorrt",
                        "num_nodes": len(step.node_names),
                        "nodes": list(step.node_names),
                        "inputs": list(step.input_names),
                        "outputs": list(step.output_names),
                        "engine": step.runner._plan.metadata(),
                    }
                )
        return {
            "backend": self._tensorplay_codegen,
            "stats": dict(self.stats),
            "segments": segments,
        }

    def report_observability(
        self,
        *,
        service: str = "tensorplay-tensorrt",
        registry: Any = None,
    ) -> dict[str, Any]:
        """Emit partitioner metrics/events to ``tp_observability`` when installed."""

        report = self.explain()
        try:
            from tp_observability.trt_metrics import (
                log_tensorrt_explain,
                record_tensorrt_explain,
            )

            record_tensorrt_explain(report, registry=registry, service=service)
            log_tensorrt_explain(report, service=service)
        except ImportError:
            pass
        return report

    def __call__(self, *args: Any) -> Any:
        if len(args) != len(self._placeholder_names):
            raise TypeError(
                f"tensorrt_partitioned region expects "
                f"{len(self._placeholder_names)} input(s), got {len(args)}"
            )
        env: dict[str, Any] = dict(zip(self._placeholder_names, args))

        for step in self._steps:
            if isinstance(step, _FallbackStep):
                if (
                    step.compiled_fn is not None
                    and step.input_names is not None
                    and step.output_names is not None
                ):
                    res = step.compiled_fn(*(env[name] for name in step.input_names))
                    if len(step.output_names) == 1:
                        env[step.output_names[0]] = res
                    else:
                        for name, value in zip(step.output_names, res):
                            env[name] = value
                else:
                    for n in step.nodes:
                        env[n.name] = _exec_node(n, env)
            else:
                sub_args = [env[name] for name in step.input_names]
                result = step.runner(*sub_args)
                if len(step.output_names) == 1:
                    env[step.output_names[0]] = result
                else:
                    for name, value in zip(step.output_names, result):
                        env[name] = value

        return _map_node_refs(self._output_spec, lambda n: env[n.name])


def _build_subgraph_module(
    seg_nodes: list[Any],
    input_names: list[str],
    output_names: list[str],
) -> Any:
    from tensorplay.graph import Graph, GraphModule

    graph = Graph()
    env: dict[str, Any] = {}
    for name in input_names:
        env[name] = graph.placeholder(name)

    for node in seg_nodes:
        resolve = lambda n: env[n.name]
        args = tuple(_map_node_refs(a, resolve) for a in node.args)
        kwargs = {k: _map_node_refs(v, resolve) for k, v in node.kwargs.items()}
        if node.op == "call_method":
            new_node = graph.call_method(node.target, args, kwargs)
        else:
            new_node = graph.call_function(node.target, args, kwargs)
        env[node.name] = new_node

    if len(output_names) == 1:
        graph.output(env[output_names[0]])
    else:
        graph.output(tuple(env[name] for name in output_names))
    return GraphModule({}, graph)


def _node_io_boundaries(
    seg_nodes: list[Any],
    external_consumers: dict[str, int],
) -> tuple[list[str], list[str]]:
    seg_names = {n.name for n in seg_nodes}
    input_names: list[str] = []
    seen_inputs: set[str] = set()
    for node in seg_nodes:
        for ref in _iter_node_refs(node.args) + _iter_node_refs(
            tuple(node.kwargs.values())
        ):
            if ref.name not in seg_names and ref.name not in seen_inputs:
                seen_inputs.add(ref.name)
                input_names.append(ref.name)

    output_names = [
        node.name for node in seg_nodes if external_consumers.get(node.name, 0) > 0
    ]
    return input_names, output_names


def _dag_cluster(
    call_nodes: list[Any],
    supported_flags: list[bool],
    min_block_size: int,
) -> list[tuple[bool, list[Any]]]:
    """Group TRT-supported nodes into maximal cycle-free topological clusters.

    Each node gets a ``(cluster_id)``. Two TRT nodes are merged when there is
    no fallback node that lies strictly between them on a directed path (i.e.
    merging cannot introduce a cycle in the contracted cluster DAG).
    """

    order = {n.name: i for i, n in enumerate(call_nodes)}
    deps: dict[str, set[str]] = {}
    for n in call_nodes:
        refs = _iter_node_refs(n.args) + _iter_node_refs(tuple(n.kwargs.values()))
        deps[n.name] = {r.name for r in refs if r.name in order}

    # Compute transitive closure of dependencies to fallback nodes.
    is_ok = {n.name: ok for n, ok in zip(call_nodes, supported_flags)}
    fb_ancestors: dict[str, set[str]] = {}
    for n in call_nodes:
        anc: set[str] = set()
        for d in deps[n.name]:
            if not is_ok[d]:
                anc.add(d)
            anc.update(fb_ancestors[d])
        fb_ancestors[n.name] = anc

    # Color TRT nodes by their sorted tuple of fallback ancestor sets:
    # two TRT nodes sharing identical fallback dependencies can NEVER form a
    # cycle through any fallback node, so merging them is provably cycle-free!
    clusters_by_key: dict[tuple[str, ...], list[Any]] = {}
    cluster_order: list[tuple[bool, tuple[str, ...] | None, list[Any]]] = []
    node_cluster_key: dict[str, tuple[str, ...] | None] = {}

    for n in call_nodes:
        if not is_ok[n.name]:
            node_cluster_key[n.name] = None
            cluster_order.append((False, None, [n]))
            continue
        key = tuple(sorted(fb_ancestors[n.name]))
        node_cluster_key[n.name] = key
        if key not in clusters_by_key:
            clusters_by_key[key] = [n]
            cluster_order.append((True, key, clusters_by_key[key]))
        else:
            clusters_by_key[key].append(n)

    # Apply min_block_size: demote undersized TRT clusters to eager nodes.
    demoted_keys = {
        key for key, grp in clusters_by_key.items() if len(grp) < min_block_size
    }

    # Topologically schedule contracted blocks preserving original node order.
    blocks: list[tuple[bool, list[Any]]] = []
    emitted_keys: set[tuple[str, ...]] = set()

    # Build a block-level dependency graph and run stable Kahn's sort.
    raw_blocks: list[tuple[bool, list[Any]]] = []
    node_to_block: dict[str, int] = {}
    for is_trt, key, grp in cluster_order:
        if not is_trt:
            bid = len(raw_blocks)
            raw_blocks.append((False, grp))
            node_to_block[grp[0].name] = bid
        elif key in demoted_keys:
            for item in grp:
                bid = len(raw_blocks)
                raw_blocks.append((False, [item]))
                node_to_block[item.name] = bid
        elif key is not None and key not in emitted_keys:
            emitted_keys.add(key)
            bid = len(raw_blocks)
            raw_blocks.append((True, grp))
            for item in grp:
                node_to_block[item.name] = bid

    indeg = [0] * len(raw_blocks)
    adj: list[set[int]] = [set() for _ in raw_blocks]
    for bid, (_is_trt, grp) in enumerate(raw_blocks):
        for n in grp:
            for d in deps[n.name]:
                src = node_to_block[d]
                if src != bid and bid not in adj[src]:
                    adj[src].add(bid)
                    indeg[bid] += 1

    ready = [bid for bid, deg in enumerate(indeg) if deg == 0]
    ready.sort(key=lambda bid: min(order[n.name] for n in raw_blocks[bid][1]))
    while ready:
        bid = ready.pop(0)
        blocks.append(raw_blocks[bid])
        for nxt in adj[bid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=lambda b: min(order[n.name] for n in raw_blocks[b][1]))

    # Safety fallback in case of unexpected graph structure.
    if len(blocks) != len(raw_blocks):
        return raw_blocks
    return blocks


def partition_and_compile(
    graph_module: Any,
    example_inputs: list[Any],
    settings: Any,
    engine_builder: Callable[[Any, list[Any], Any], Any] = build_engine,
) -> PartitionedRunner | None:
    """Partition ``graph_module`` if it mixes supported and unsupported ops.

    Returns ``None`` when the graph is either fully TRT-supported (caller
    should use the single-engine fast path) or yields zero TRT engines.
    """

    from .conversion import impl  # noqa: F401
    import tensorplay as tp

    nodes = list(graph_module.graph.nodes)
    placeholders = [n for n in nodes if n.op == "placeholder"]
    call_nodes = [n for n in nodes if n.op in ("call_function", "call_method")]
    outputs = [n for n in nodes if n.op == "output"]
    if not call_nodes or not outputs:
        return None

    stax_ops = (
        settings.effective_stax_ops()
        if hasattr(settings, "effective_stax_ops")
        else frozenset()
    )
    supported_flags = [_is_trt_supported(n, stax_ops) for n in call_nodes]
    num_supported = sum(supported_flags)
    if num_supported == 0 or num_supported == len(call_nodes):
        return None

    min_block = int(getattr(settings, "min_block_size", 1))
    raw_segments = _dag_cluster(call_nodes, supported_flags, min_block)

    # Merge adjacent fallback blocks so Stax receives fused multi-node subgraphs.
    merged_segments: list[tuple[bool, list[Any]]] = []
    for is_trt, seg_nodes in raw_segments:
        if not is_trt and merged_segments and not merged_segments[-1][0]:
            merged_segments[-1][1].extend(seg_nodes)
        else:
            merged_segments.append((is_trt, list(seg_nodes)))
    raw_segments = merged_segments

    seg_id_by_name: dict[str, int] = {}
    for seg_id, (_is_trt, seg_nodes) in enumerate(raw_segments):
        for n in seg_nodes:
            seg_id_by_name[n.name] = seg_id

    external_consumers: dict[str, int] = {}
    for seg_id, (_is_trt, seg_nodes) in enumerate(raw_segments):
        for n in seg_nodes:
            refs = _iter_node_refs(n.args) + _iter_node_refs(
                tuple(n.kwargs.values())
            )
            for ref in refs:
                if seg_id_by_name.get(ref.name) != seg_id:
                    external_consumers[ref.name] = (
                        external_consumers.get(ref.name, 0) + 1
                    )
    out_node = outputs[-1]
    for ref in _iter_node_refs(out_node.args[0]):
        external_consumers[ref.name] = external_consumers.get(ref.name, 0) + 1

    placeholder_names = [p.name for p in placeholders]
    if len(example_inputs) != len(placeholder_names):
        return None
    env: dict[str, Any] = dict(zip(placeholder_names, example_inputs))

    steps: list[_TrtStep | _FallbackStep] = []
    num_engines = 0
    trt_node_count = 0
    fallback_node_count = 0

    with tp.no_grad():
        fb_mode = (
            settings.effective_fallback_backend()
            if hasattr(settings, "effective_fallback_backend")
            else getattr(settings, "fallback_backend", "eager")
        )

        def _compile_fallback_segment(seg_nodes: list[Any]) -> _FallbackStep:
            # Step eagerly first so env gets exact boundary values.
            for n in seg_nodes:
                env[n.name] = _exec_node(n, env)
            if fb_mode == "stax":
                in_fb, out_fb = _node_io_boundaries(seg_nodes, external_consumers)
                if in_fb and out_fb:
                    try:
                        fb_gm = _build_subgraph_module(seg_nodes, in_fb, out_fb)
                        fb_inputs = [env[name] for name in in_fb]
                        fb_compiled = tp.compile(fb_gm, backend="stax")
                        _ = fb_compiled(*fb_inputs)
                        return _FallbackStep(
                            nodes=list(seg_nodes),
                            compiled_fn=fb_compiled,
                            input_names=in_fb,
                            output_names=out_fb,
                            backend_name="stax",
                        )
                    except Exception:
                        log.debug(
                            "stax fallback failed for %d-node segment; using eager",
                            len(seg_nodes),
                            exc_info=True,
                        )
            return _FallbackStep(nodes=list(seg_nodes), backend_name="eager")

        for is_trt, seg_nodes in raw_segments:
            if not is_trt:
                steps.append(_compile_fallback_segment(seg_nodes))
                fallback_node_count += len(seg_nodes)
                continue

            in_names, out_names = _node_io_boundaries(seg_nodes, external_consumers)
            if not out_names or not in_names:
                steps.append(_compile_fallback_segment(seg_nodes))
                fallback_node_count += len(seg_nodes)
                continue

            sub_inputs = [env[name] for name in in_names]
            sub_dyn = None
            if settings.dynamic_shapes:
                sub_dyn = {
                    k: v for k, v in settings.dynamic_shapes.items() if k in in_names
                } or None
            sub_settings = replace(settings, dynamic_shapes=sub_dyn)
            sub_gm = _build_subgraph_module(seg_nodes, in_names, out_names)

            try:
                plan = engine_builder(sub_gm, sub_inputs, sub_settings)
                runner = Runner(plan, sub_settings)
                sub_out = runner(*sub_inputs)
                if len(out_names) == 1:
                    env[out_names[0]] = sub_out
                else:
                    for name, val in zip(out_names, sub_out):
                        env[name] = val
                steps.append(
                    _TrtStep(
                        input_names=in_names,
                        output_names=out_names,
                        runner=runner,
                        node_names=[n.name for n in seg_nodes],
                    )
                )
                num_engines += 1
                trt_node_count += len(seg_nodes)
            except Exception:
                log.warning(
                    "tensorrt subgraph build failed (%d nodes); falling back",
                    len(seg_nodes),
                    exc_info=True,
                )
                if settings.pass_through_build_failures:
                    raise
                steps.append(_compile_fallback_segment(seg_nodes))
                fallback_node_count += len(seg_nodes)

    if num_engines == 0:
        return None

    stats = {
        "trt_nodes": trt_node_count,
        "fallback_nodes": fallback_node_count,
        "stax_nodes": sum(
            len(s.nodes)
            for s in steps
            if isinstance(s, _FallbackStep) and s.backend_name == "stax"
        ),
        "num_engines": num_engines,
        "num_segments": len(steps),
    }
    return PartitionedRunner(
        placeholder_names=placeholder_names,
        output_spec=out_node.args[0],
        steps=steps,
        stats=stats,
    )
