# How it lowers

The canonical captured graph is translated into strongly-typed TensorRT layers
directly by a node-by-node interpreter: each supported operation has one
converter registered by name.

- **Constants & Numerical Stability**: `bfloat16` constants are materialized
  via `float32` + `add_cast(DataType.BF16)`. `rms_norm` and `layer_norm`
  accumulate mean/variance in `FP32` for `FP16`/`BF16` inputs to avoid overflow.
- **Strongly-Typed Precision & Q/DQ (`CONVERTERS_ABI = 9`)**:
  - `fp16` and `bf16` cast floating inputs into target precision and cast
    outputs back to `float32`.
  - `int8` and `fp8` run on an `FP16` activation backbone with per-layer
    `linear`/`matmul`/`conv` symmetric Q/DQ, auto-calibrated per-node
    activations, 1-D per-output-channel (`axis=0`) linear weights, and optional
    SmoothQuant outlier migration (`x' = x / s`, `w' = w * s`).
  - `fp4` lowers `linear` layers whose `K % 16 == 0` via Blackwell
    `IDynamicQuantizeLayer(axis=rank-1, block_size=16, FP4, FP8)` +
    `IDequantizeLayer`.
- **Native Fused Norms**: `group_norm` and `instance_norm` lower to
  `add_normalization_v2` on TRT 10.15+/11 (single fused kernel) and fall back
  cleanly to `add_normalization` + affine scale/shift on TRT 10.0–10.14.
- **Dynamic Shapes**: rank alignment (`prepend_ones`), shape ops (`flatten`,
  `squeeze`, `unsqueeze`, `zeros_like`, `ones_like`), `rms_norm`, `layer_norm`,
  `matmul`, `rotary_embedding`, and causal `scaled_dot_product_attention`
  (`IFillLayer(LINSPACE)`) operate on `IShapeLayer` tensors.
- **DAG-Aware Partitioning & Stax Fallback**: when `partition=True`, TRT nodes
  are clustered by fallback-ancestor signature so independent branches merge
  into single cycle-free engines; clusters below `min_block_size` fall back to
  `eager` or `stax` (`fallback_backend="stax"`).
- **Timing Cache & Zero-Copy CUDA Graph Runtime**: persistent `ITimingCache`
  speeds up builds across processes; `cuda_graph=True` captures on a
  dedicated non-default stream and skips `copy_` for unchanged live tensors via
  `weakref` + `(data_ptr, _version)` identity tracking.
- **AOT & Observability**: `Runner.save()` / `load_runner()`,
  `Runner.fork_context()`, `Runner.refit()`, `explain()`, `benchmark()`, and
  `report_observability()` (integrating with `tp_observability`).
