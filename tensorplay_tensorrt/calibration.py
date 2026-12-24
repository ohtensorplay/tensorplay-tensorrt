"""Automatic symmetric PTQ calibration & SmoothQuant stats for TensorRT.

Walks a captured ``GraphModule`` over one or more calibration input batches in
``tp.no_grad()`` and records:
- per-tensor symmetric ``absmax`` (or percentile) scales for every floating
  placeholder and intermediate node;
- 1-D per-output-channel (``axis=0``) scales for 2-D weight tensors;
- 1-D per-input-channel (``axis=-1``) absmax vectors for SmoothQuant outlier
  migration (``x' = x / s``, ``w' = w * s``).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "calibrate_callable",
    "calibrate_graph",
    "calibrate_graph_detailed",
    "calibrate_graph_full",
]

_QMAX_BY_PRECISION = {
    "int8": 127.0,
    "fp8": 448.0,
    "fp4": 6.0,
}


def _map_refs(value: Any, fn: Callable[[Any], Any]) -> Any:
    if isinstance(value, list):
        return [_map_refs(item, fn) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_refs(item, fn) for item in value)
    if hasattr(value, "op") and hasattr(value, "name"):
        return fn(value)
    return value


def _is_float_tensor(value: Any) -> bool:
    dtype = getattr(value, "dtype", None)
    if dtype is None or not hasattr(value, "shape"):
        return False
    stem = str(dtype).rsplit(".", 1)[-1].lower()
    return stem in ("float16", "bfloat16", "float32", "float64")


def _measure_abs(tensor: Any, percentile: float) -> float | None:
    try:
        if tensor.numel() == 0:
            return None
        flat = tensor.detach().float().abs()
        if percentile >= 100.0:
            return float(flat.max().item())
        import numpy as np

        arr = flat.reshape(-1).cpu().numpy()
        return float(np.percentile(arr, percentile))
    except Exception:
        return None


def _measure_row_absmax(tensor: Any) -> Any | None:
    try:
        if len(tuple(tensor.shape)) != 2 or tensor.numel() == 0:
            return None
        import numpy as np

        arr = tensor.detach().float().abs().cpu().numpy()
        return np.maximum(arr.max(axis=1), 0.0).astype(np.float32)
    except Exception:
        return None


def _measure_col_absmax(tensor: Any) -> Any | None:
    try:
        shape = tuple(int(d) for d in tensor.shape)
        if len(shape) < 2 or tensor.numel() == 0:
            return None
        import numpy as np

        arr = tensor.detach().float().abs().reshape(-1, shape[-1]).cpu().numpy()
        return np.maximum(arr.max(axis=0), 0.0).astype(np.float32)
    except Exception:
        return None


def _exec_node(node: Any, env: Mapping[str, Any]) -> Any:
    resolve = lambda n: env[n.name]
    args = [_map_refs(a, resolve) for a in node.args]
    kwargs = {k: _map_refs(v, resolve) for k, v in node.kwargs.items()}
    if node.op == "call_method":
        return getattr(args[0], str(node.target))(*args[1:], **kwargs)
    return node.target(*args, **kwargs)


def calibrate_graph_full(
    graph_module: Any,
    calibration_batches: Sequence[Sequence[Any]],
    *,
    precision: str = "fp8",
    percentile: float = 100.0,
) -> tuple[dict[str, float], dict[str, Any], dict[str, Any]]:
    """Return ``(tensor_scales, channel_axis0_scales, col_absmax)``."""

    import numpy as np
    import tensorplay as tp

    qmax = _QMAX_BY_PRECISION.get(precision)
    if qmax is None:
        raise ValueError(
            f"calibration supports precision in {tuple(_QMAX_BY_PRECISION)}, "
            f"got {precision!r}"
        )
    if not (0.0 < float(percentile) <= 100.0):
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")

    nodes = list(graph_module.graph.nodes)
    placeholders = [n for n in nodes if n.op == "placeholder"]
    observed_max: dict[str, float] = {}
    observed_rows: dict[str, np.ndarray] = {}
    observed_cols: dict[str, np.ndarray] = {}

    def _record(name: str, val: Any, is_placeholder: bool = False) -> None:
        if not _is_float_tensor(val):
            return
        m = _measure_abs(val, float(percentile))
        if m is not None and m > observed_max.get(name, 0.0):
            observed_max[name] = m
        if is_placeholder and len(tuple(val.shape)) == 2:
            rows = _measure_row_absmax(val)
            if rows is not None:
                prev = observed_rows.get(name)
                if prev is None or prev.shape != rows.shape:
                    observed_rows[name] = rows
                else:
                    observed_rows[name] = np.maximum(prev, rows)
        if len(tuple(val.shape)) >= 2:
            cols = _measure_col_absmax(val)
            if cols is not None:
                prev_c = observed_cols.get(name)
                if prev_c is None or prev_c.shape != cols.shape:
                    observed_cols[name] = cols
                else:
                    observed_cols[name] = np.maximum(prev_c, cols)

    with tp.no_grad():
        for batch in calibration_batches:
            if len(batch) != len(placeholders):
                raise ValueError(
                    f"calibration batch expected {len(placeholders)} inputs, "
                    f"got {len(batch)}"
                )
            env: dict[str, Any] = {}
            for ph, sample in zip(placeholders, batch):
                env[ph.name] = sample
                _record(ph.name, sample, is_placeholder=True)
            for node in nodes:
                if node.op in ("call_function", "call_method"):
                    out = _exec_node(node, env)
                    env[node.name] = out
                    _record(node.name, out, is_placeholder=False)

    tensor_scales = {name: max(val / qmax, 1e-6) for name, val in observed_max.items()}
    channel_scales = {
        name: np.maximum(rows / qmax, 1e-6).astype(np.float32)
        for name, rows in observed_rows.items()
    }
    return tensor_scales, channel_scales, observed_cols


def calibrate_graph_detailed(
    graph_module: Any,
    calibration_batches: Sequence[Sequence[Any]],
    *,
    precision: str = "fp8",
    percentile: float = 100.0,
) -> tuple[dict[str, float], dict[str, Any]]:
    tensor_scales, channel_scales, _ = calibrate_graph_full(
        graph_module,
        calibration_batches,
        precision=precision,
        percentile=percentile,
    )
    return tensor_scales, channel_scales


def calibrate_graph(
    graph_module: Any,
    calibration_batches: Sequence[Sequence[Any]],
    *,
    precision: str = "fp8",
    percentile: float = 100.0,
) -> dict[str, float]:
    tensor_scales, _, _ = calibrate_graph_full(
        graph_module,
        calibration_batches,
        precision=precision,
        percentile=percentile,
    )
    return tensor_scales


def calibrate_callable(
    fn: Callable[..., Any],
    calibration_batches: Sequence[Sequence[Any]],
    *,
    precision: str = "fp8",
    percentile: float = 100.0,
) -> dict[str, float]:
    import tensorplay as tp

    if not calibration_batches:
        raise ValueError("calibration_batches must be non-empty")
    captured: list[Any] = []

    def _capture(gm: Any, _inputs: list[Any]) -> Any:
        captured.append(gm)
        return gm

    compiled = tp.compile(fn, backend=_capture)
    with tp.no_grad():
        _ = compiled(*calibration_batches[0])
    if not captured:
        raise RuntimeError("failed to capture graph for calibration")
    return calibrate_graph(
        captured[0],
        calibration_batches,
        precision=precision,
        percentile=percentile,
    )
