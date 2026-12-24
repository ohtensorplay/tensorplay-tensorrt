# Scope and options

## Scope

- **Inference regions only.** Training regions are wrapped ahead-of-time by the
  compiler frontend: the forward pass goes through this backend, the backward
  pass stays traced.
- **Static and dynamic shapes.** Pass `dynamic_shapes={name: (min, opt, max)}`
  to build an optimization profile covering a range of input dimensions.
  Out-of-range runtime shapes seamlessly fall back when
  `fallback_out_of_range=True`.
- **DAG-aware mixed-graph partitioning.** When `partition=True` (default),
  unsupported operations do not force the whole region back to eager:
  independent TRT-supported branches are merged into cycle-free engines, tiny
  islands below `min_block_size` fall back, and `fallback_backend="stax"`
  routes fallback ops through Stax.
- **Strongly-typed TensorRT 10/11.** Verified across both TensorRT 10.8
  (Blackwell `sm_120`) and TensorRT 11.3 (Ampere `sm_86`): supports `fp32`,
  `tf32`, `fp16`, `bf16`, `int8`, `fp8`, and Blackwell `fp4` (NVFP4 block-16).
- **A failed engine build** runs the region (or subgraph) uncompiled instead
  of failing the compile, unless `pass_through_build_failures=True` is passed.

## Options

Passed through `tp.compile(..., backend="tensorrt", options={...})`:

| Option | Default | Meaning |
| --- | --- | --- |
| `precision` | `"fp32"` | `"fp32"`, `"fp16"`, `"bf16"`, `"int8"`, `"fp8"`, or Blackwell `"fp4"` |
| `quant_spec` | `None` | declarative `QuantSpec` preset (`nvfp4`, `fp8`, `int8_smoothquant`) |
| `freeze_weights` | `False` | `True` (freeze `nn.Parameter`s) or tuple of placeholder names to fold as refittable TRT constants |
| `hybrid_mode` | `"trt_only"` | `"trt_only"` or `"trt_stax_llm"` (routes attention to Stax, GEMM/MLP/Norm/RoPE to TRT) |
| `stax_ops` | `()` | explicit op names routed to fused Stax subgraphs |
| `cpp_runtime` | `False` | use on-demand compiled C++20 `libtp_trt_cpp_v1.so` runtime when `NvInfer.h` is present |
| `workspace_bytes` | builder default | workspace pool ceiling |
| `cache_dir` | `~/.cache/tensorplay-tensorrt` | serialized-engine & timing-cache directory; `None` disables caching |
| `pass_through_build_failures` | `False` | raise on engine-build failure instead of falling back |
| `dynamic_shapes` | `None` | `{input_name: (min_shape, opt_shape, max_shape)}` optimization profiles |
| `quant_scales` | `None` | `{name: scale}` per-tensor symmetric scale overrides |
| `calibrate` | `True` | auto-calibrate per-node & per-channel (`axis=0`) scales for INT8/FP8 |
| `calibration_percentile` | `100.0` | percentile `(0, 100]` for PTQ calibration |
| `smooth_quant` | `False` | enable SmoothQuant activation-to-weight outlier migration |
| `smooth_quant_alpha` | `0.5` | SmoothQuant migration strength `[0, 1]` |
| `tf32` | `None` | explicitly enable/disable `BuilderFlag.TF32` |
| `refit` | `False` | build with `BuilderFlag.REFIT` for `Runner.refit(weights)` |
| `partition` | `True` | split mixed graphs into cycle-free TRT subgraphs + fallback ops |
| `min_block_size` | `1` | minimum TRT node count per partitioned subgraph |
| `fallback_backend` | `"eager"` | `"eager"` or `"stax"` for fallback segments |
| `cuda_graph` | `False` | capture & replay static-shape CUDA executions with zero-copy input elision |
| `timing_cache` | `True` | persist TensorRT `ITimingCache` in `cache_dir` |
| `optimization_level` | `None` | TensorRT `builder_optimization_level` (`0..5`) |
| `direct_io` | `False` | set `BuilderFlag.DIRECT_IO` |
| `hardware_compatible` | `False` | request Ampere+ hardware-compatible engine plans |
| `weight_streaming` | `False` | set `BuilderFlag.WEIGHT_STREAMING` |
| `fallback_out_of_range` | `True` | fall back to traced graph if runtime shape exceeds dynamic profile |
