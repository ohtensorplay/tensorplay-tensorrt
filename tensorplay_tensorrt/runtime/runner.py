"""Engine execution for the TensorRT backend.

One :class:`Runner` wraps a deserialized engine.  Buffers are addressed by
raw device pointer: a CUDA input keeps its device memory end to end, a host
input is staged onto the device, and outputs are allocated fresh on every
call so no result can be served from a previous one.  Launches land on
TensorPlay's current stream so capture windows and stream discipline hold.

Next-gen runtime capabilities:
- ``cuda_graph=True`` captures static-shape CUDA launches into a
  ``tp.cuda.CUDAGraph`` and replays them in a single driver call.
- **Profile guard**: validates runtime input shapes against the compiled
  optimization profile and seamlessly falls back to the traced graph when
  ``fallback_out_of_range=True``.
- ``fork_context()`` creates a concurrent execution context sharing the same
  deserialized ``ICudaEngine`` without duplicating VRAM.
- ``refit(weights)`` updates named engine weights in place when built with
  ``refit=True``.
- ``save(path)`` / ``load_runner(path)`` for standalone AOT deployment.
- ``explain()`` metadata & ``benchmark(...)`` CUDA-Event latency comparison.
"""

from __future__ import annotations

import logging
import weakref
from typing import Any, Callable, Mapping

from .engine_cache import load_engine_artifact, save_engine_artifact

__all__ = ["Runner", "load_runner"]

log = logging.getLogger(__name__)


class Runner:
    """Executable wrapper around one built engine."""

    def __init__(
        self,
        plan: Any,
        settings: Any,
        fallback_fn: Callable[..., Any] | None = None,
    ) -> None:
        import tensorplay

        self._plan = plan
        self._settings = settings
        self._fallback_fn = fallback_fn
        self._context = plan.engine.create_execution_context()
        self._tp = tensorplay
        self._name = "tensorrt"
        # Visible through the compiled region's cache so callers (and tests)
        # can tell a TensorRT product from an interpreter fallback.
        self._tensorplay_codegen = "tensorrt"

        # Fast-path metadata for static-shape engines.
        self._is_dynamic = bool(getattr(plan, "is_dynamic", False))
        self._cuda_graph_enabled = bool(
            getattr(settings, "cuda_graph", False) and not self._is_dynamic
        )
        self._fallback_oob = bool(
            getattr(settings, "fallback_out_of_range", True)
        )
        self._cuda_graph: Any = None
        self._cg_inputs: list[Any] | None = None
        self._cg_input_sigs: list[tuple[int, int, Any]] | None = None
        self._cg_outputs: list[Any] | None = None
        self._cg_stream: Any = None
        self._oob_fallbacks = 0
        self._exec_stream: Any = None
        self._cpp_handle: Any = None
        if (
            getattr(settings, "cpp_runtime", False)
            and not self._is_dynamic
            and getattr(plan, "engine_bytes", None) is not None
        ):
            try:
                from .cpp_runtime import CppTrtHandle

                io_names = list(plan.input_names) + list(plan.output_names)
                self._cpp_handle = CppTrtHandle(
                    plan.engine_bytes,
                    io_names,
                    cache_dir=getattr(settings, "cache_dir", None),
                )
            except Exception:
                log.debug("C++20 TRT runtime unavailable; using Python context", exc_info=True)
                self._cpp_handle = None

    def _on_cuda(self, value: Any) -> bool:
        device = getattr(value, "device", None)
        return device is not None and device.is_cuda()

    def _get_non_default_stream(self) -> Any:
        stream = self._tp.cuda.current_stream()
        if getattr(stream, "cuda_stream", 0) != 0:
            return stream
        if self._exec_stream is None:
            self._exec_stream = self._tp.cuda.Stream()
        return self._exec_stream

    def _prepare_input(self, value: Any) -> Any:
        tensor = value
        if not self._on_cuda(tensor):
            tensor = tensor.to("cuda")
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        return tensor

    def _check_profile(self, prepared: list[Any]) -> bool:
        plan = self._plan
        if not hasattr(plan, "in_profile"):
            return True
        for name, tensor in zip(plan.input_names, prepared):
            sh = tuple(int(d) for d in tensor.shape)
            if not plan.in_profile(name, sh):
                return False
        return True

    def _tensor_sig(self, tensor: Any) -> tuple[int, int, Any]:
        try:
            ref: Any = weakref.ref(tensor)
        except TypeError:
            ref = None
        return (int(tensor.data_ptr()), int(getattr(tensor, "_version", -1)), ref)

    def _run_cpp_cuda_graph(self, prepared: list[Any]) -> list[Any]:
        plan = self._plan
        tp = self._tp
        if self._cg_inputs is None:
            self._cg_inputs = [t.clone() for t in prepared]
            self._cg_input_sigs = [self._tensor_sig(t) for t in prepared]
            self._cg_outputs = [
                tp.empty(plan.io_shapes[name], dtype=plan.io_dtypes[name], device="cuda")
                for name in plan.output_names
            ]
        else:
            cg_sigs = self._cg_input_sigs
            for idx, (dst, src) in enumerate(zip(self._cg_inputs, prepared)):
                ptr, ver, ref = cg_sigs[idx]
                alive = ref() if ref is not None else None
                cur_ver = int(getattr(src, "_version", -1))
                if (
                    alive is not src
                    or cur_ver < 0
                    or cur_ver != ver
                    or int(src.data_ptr()) != ptr
                ):
                    dst.copy_(src)
                    cg_sigs[idx] = self._tensor_sig(src)
        ptrs = [int(t.data_ptr()) for t in self._cg_inputs] + [
            int(o.data_ptr()) for o in self._cg_outputs
        ]
        stream = tp.cuda.current_stream()
        self._cpp_handle.run_graphed(ptrs, int(stream.cuda_stream))
        self._cuda_graph = True
        return [out.clone() for out in self._cg_outputs]

    def _run_cuda_graph(self, prepared: list[Any]) -> list[Any]:
        if self._cpp_handle is not None:
            return self._run_cpp_cuda_graph(prepared)
        plan = self._plan
        context = self._context
        tp = self._tp

        if self._cuda_graph is None:
            cg_inputs = [t.clone() for t in prepared]
            cg_sigs = [self._tensor_sig(t) for t in prepared]
            cg_outputs = [
                tp.empty(plan.io_shapes[name], dtype=plan.io_dtypes[name], device="cuda")
                for name in plan.output_names
            ]
            for name, buf in zip(plan.input_names, cg_inputs):
                context.set_tensor_address(name, buf.data_ptr())
            for name, buf in zip(plan.output_names, cg_outputs):
                context.set_tensor_address(name, buf.data_ptr())

            # Use a dedicated non-default stream so TensorRT never injects
            # hidden cudaStreamSynchronize() calls on stream 0.
            cap_stream = self._get_non_default_stream()
            with tp.cuda.stream(cap_stream):
                if not context.execute_async_v3(cap_stream.cuda_stream):
                    raise RuntimeError("TensorRT engine warmup execution failed")
                cap_stream.synchronize()

            g = tp.cuda.CUDAGraph()
            with tp.cuda.graph(g, stream=cap_stream):
                if not context.execute_async_v3(cap_stream.cuda_stream):
                    raise RuntimeError("TensorRT engine CUDA graph capture failed")

            self._cg_inputs = cg_inputs
            self._cg_input_sigs = cg_sigs
            self._cg_outputs = cg_outputs
            self._cg_stream = cap_stream
            self._cuda_graph = g
        else:
            # Zero-copy elision: skip dst.copy_(src) for unchanged live tensors
            # (weights, RoPE tables, static buffers) verified by object identity
            # via weakref + (data_ptr, _version) — immune to allocator reuse and
            # in-place mutation while never leaking VRAM.
            cg_sigs = self._cg_input_sigs
            for idx, (dst, src) in enumerate(zip(self._cg_inputs, prepared)):
                ptr, ver, ref = cg_sigs[idx]
                alive = ref() if ref is not None else None
                cur_ver = int(getattr(src, "_version", -1))
                if (
                    alive is not src
                    or cur_ver < 0
                    or cur_ver != ver
                    or int(src.data_ptr()) != ptr
                ):
                    dst.copy_(src)
                    cg_sigs[idx] = self._tensor_sig(src)

        self._cuda_graph.replay()
        return [out.clone() for out in self._cg_outputs]

    def fork_context(self) -> "Runner":
        """Create a new Runner with its own execution context sharing the engine."""

        return Runner(
            self._plan,
            self._settings,
            fallback_fn=self._fallback_fn,
        )

    def save(self, path: str) -> tuple[str, str]:
        """Serialize this runner's engine and manifest for AOT deployment."""

        return save_engine_artifact(self._plan, path)

    def explain(self) -> dict[str, Any]:
        """Return structured engine, profile, cache, and runtime metadata."""

        meta = (
            self._plan.metadata()
            if hasattr(self._plan, "metadata")
            else {"input_names": list(self._plan.input_names)}
        )
        return {
            "backend": self._tensorplay_codegen,
            "cuda_graph": self._cuda_graph_enabled,
            "cuda_graph_captured": self._cuda_graph is not None,
            "cpp_runtime": self._cpp_handle is not None,
            "oob_fallbacks": self._oob_fallbacks,
            "engine": meta,
        }

    def report_observability(
        self,
        *,
        service: str = "tensorplay-tensorrt",
        registry: Any = None,
    ) -> dict[str, Any]:
        """Emit engine metrics/events to ``tp_observability`` when installed."""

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

    def refit(self, weights: Mapping[str, Any]) -> bool:
        """Update named frozen weights inside a refittable engine without rebuild."""

        from ..conversion._trt import _trt, _trt_logger
        import numpy as np

        trt = _trt()
        refitter = trt.Refitter(self._plan.engine, _trt_logger())
        dtype_hints = getattr(self._plan, "frozen_weight_dtypes", {})
        np_map = {
            "float16": np.float16,
            "float32": np.float32,
            "bfloat16": np.float32,
            "int32": np.int32,
            "int64": np.int64,
        }
        for name, value in weights.items():
            arr = (
                value.detach().cpu().numpy()
                if hasattr(value, "detach")
                else np.asarray(value)
            )
            hint = dtype_hints.get(name)
            if hint in np_map:
                arr = arr.astype(np_map[hint])
            arr = np.ascontiguousarray(arr)
            trt_w = trt.Weights(arr)
            updated = False
            if hasattr(refitter, "set_named_weights"):
                updated = bool(refitter.set_named_weights(name, trt_w))
            if not updated:
                updated = bool(
                    refitter.set_weights(name, trt.WeightsRole.CONSTANT, trt_w)
                )
            if not updated:
                raise RuntimeError(f"TensorRT refit failed for weight {name!r}")
        ok = bool(refitter.refit_cuda_engine())
        if ok:
            # Invalidate captured graph so next call uses updated weights.
            self._cuda_graph = None
            self._cg_inputs = None
            self._cg_input_sigs = None
            self._cg_outputs = None
        return ok

    def benchmark(
        self,
        *args: Any,
        eager: Callable[..., Any] | None = None,
        warmup: int = 10,
        iters: int = 50,
    ) -> dict[str, float]:
        """Measure CUDA latency of this TRT runner (and optionally eager)."""

        tp = self._tp

        def _time_ms(fn: Callable[..., Any]) -> float:
            for _ in range(warmup):
                fn(*args)
            tp.cuda.synchronize()
            start = tp.cuda.Event(enable_timing=True)
            end = tp.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn(*args)
            end.record()
            tp.cuda.synchronize()
            return float(start.elapsed_time(end)) / float(iters)

        trt_ms = _time_ms(self)
        result: dict[str, float] = {"trt_ms": trt_ms}
        ref = eager if eager is not None else self._fallback_fn
        if ref is not None:
            eager_ms = _time_ms(ref)
            result["eager_ms"] = eager_ms
            result["speedup"] = eager_ms / trt_ms if trt_ms > 0 else float("inf")
        return result

    def __call__(self, *args: Any) -> Any:
        plan = self._plan
        context = self._context

        # If weights were folded into TRT constants (freeze_weights), callers
        # may pass either the full original arg tuple or only the active inputs.
        active_indices = getattr(plan, "active_input_indices", None)
        expected_total = getattr(plan, "expected_total_args", len(plan.input_names))
        if active_indices is not None and len(args) == expected_total:
            active_args = tuple(args[i] for i in active_indices)
        elif len(args) == len(plan.input_names):
            active_args = args
        else:
            raise TypeError(
                f"{self._name} region expects {len(plan.input_names)} "
                f"(or {expected_total}) input(s), got {len(args)}"
            )

        all_host = all(not self._on_cuda(value) for value in active_args)

        prepared: list[Any] = []
        for name, value in zip(plan.input_names, active_args):
            tensor = self._prepare_input(value)
            target_dtype = plan.io_dtypes[name]
            if getattr(tensor, "dtype", None) != target_dtype:
                tensor = tensor.to(target_dtype)
            prepared.append(tensor)

        if (
            self._fallback_oob
            and self._fallback_fn is not None
            and not self._check_profile(prepared)
        ):
            self._oob_fallbacks += 1
            log.debug(
                "tensorrt input shape outside optimization profile; "
                "running fallback graph"
            )
            return self._fallback_fn(*args)

        if self._cuda_graph_enabled and not all_host:
            outputs = self._run_cuda_graph(prepared)
            return outputs[0] if len(outputs) == 1 else tuple(outputs)

        if self._cpp_handle is not None and not self._is_dynamic:
            outputs = [
                self._tp.empty(
                    plan.io_shapes[name],
                    dtype=plan.io_dtypes[name],
                    device="cuda",
                )
                for name in plan.output_names
            ]
            ptrs = [int(t.data_ptr()) for t in prepared] + [
                int(o.data_ptr()) for o in outputs
            ]
            stream = self._tp.cuda.current_stream()
            self._cpp_handle.enqueue_v3(ptrs, int(stream.cuda_stream))
            if all_host:
                outputs = [out.cpu() for out in outputs]
            return outputs[0] if len(outputs) == 1 else tuple(outputs)

        for name, tensor in zip(plan.input_names, prepared):
            if self._is_dynamic and -1 in plan.io_shapes[name]:
                context.set_input_shape(name, tuple(int(d) for d in tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())

        outputs = []
        for name in plan.output_names:
            out_shape = (
                tuple(int(d) for d in context.get_tensor_shape(name))
                if self._is_dynamic
                else plan.io_shapes[name]
            )
            out = self._tp.empty(
                out_shape,
                dtype=plan.io_dtypes[name],
                device="cuda",
            )
            context.set_tensor_address(name, out.data_ptr())
            outputs.append(out)

        stream = self._tp.cuda.current_stream()
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT engine execution failed")

        # Keep staged host buffers alive through async enqueue; return host
        # results if all inputs lived on the host.
        if all_host:
            outputs = [out.cpu() for out in outputs]
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


def load_runner(path: str, cuda_graph: bool = False) -> Runner:
    """Load a standalone AOT-exported ``.engine`` + ``.json`` Runner."""

    from ..settings import CompilationSettings

    plan = load_engine_artifact(path)
    settings = CompilationSettings(
        precision=plan.precision,
        cuda_graph=cuda_graph,
    )
    return Runner(plan, settings)
