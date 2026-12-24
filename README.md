# tensorplay-tensorrt

NVIDIA TensorRT compiler backend for [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) — part of the [TensorPlay Mega](https://www.tensorplay.cn/) open full stack (*Travel light. Reach the frontier.*).

[Website](https://www.tensorplay.cn/) · [Backend Manual](https://www.tensorplay.cn/docs/backends/tensorrt/) · [Docs](https://www.tensorplay.cn/docs/) · [MegaHub](https://mega.tensorplay.cn/)

Installing this package registers a backend under the
`tensorplay_compiler_backends` entry-point group, so the name `tensorrt`
becomes available to the TensorPlay compiler:

```python
import tensorplay as tp

model = ...                                  # an inference region
optimized = tp.compile(
    model,
    backend="tensorrt",
    options={"precision": "fp16", "cuda_graph": True},
)
out = optimized(x)                           # engines build on first use
```

## Highlights (v0.4.0)

- **Declarative `QuantSpec` & Offline Weight Constant Folding (`freeze_weights`)**: clean hardware-native presets (`QuantSpec.nvfp4()`, `QuantSpec.fp8()`, `QuantSpec.int8_smoothquant()`) that fold weights into named TRT `IConstantLayer` nodes at build time (cutting FP8/INT8 engine size in half and enabling genuine in-place `Runner.refit(weights)` without rebuild).
- **TRT ↔ Stax Hybrid Co-Compilation (`hybrid_mode="trt_stax_llm"`, `stax_ops`)**: intentionally delegates attention/dynamic ops to fused multi-node Stax subgraphs while TensorRT owns GEMM/MLP/Norm/RoPE engines over zero-copy CUDA tensors.
- **Optional C++20 Native Runtime (`cpp_runtime=True`)**: compiles `csrc/trt_fast_runtime.cpp` on demand against `NvInfer.h` + `libnvinfer.so` for direct C++ `enqueueV3` dispatch, with automatic Python fallback when C++ headers are absent.
- **Cross-version strongly-typed TensorRT 10/11**: creates `STRONGLY_TYPED` networks cleanly across both **TRT 10.8+** and **TRT 11.3+** — supporting **`fp32`**, **`tf32`**, **`fp16`**, **`bf16`**, **`int8`**, **`fp8`**, and **Blackwell `fp4` (`NVFP4` block-16 FP4 + FP8 scales via `IDynamicQuantizeLayer`)**.
- **Automatic PTQ Calibration & SmoothQuant**: `calibrate=True` (default for `int8`/`fp8`) computes per-node symmetric `absmax`/percentile scales + 1-D per-output-channel (`axis=0`) weight scales; optional `smooth_quant=True` migrates activation outliers into linear weights (`x' = x / s`, `w' = w * s`).
- **Mega TensorPlay Ecosystem Integration**:
  - **TRT + Stax** mixed execution (`fallback_backend="stax"`).
  - **`tensorplay.ao.quantization.backend_config.tensorrt`** symmetric INT8/FP8/FP16 config.
  - **`megaInfer`** direct single-input AOT `.engine` export (`export_embodied_trt_engine`, bypassing ONNX).
  - **`megaRL`** `TrtRolloutPolicy` with CUDA Graph replay + in-place `Runner.refit(weights)`.
  - **`tensorplay-observability`** Prometheus/JSON reporting (`report_observability()`).
- **DAG-Aware Cycle-Free Partitioner**: merges independent TRT-supported branches around unrelated fallback nodes without creating cycles, filters tiny islands via `min_block_size`, and exposes structured `explain()` reports.
- **Persistent Timing Cache & Zero-Copy CUDA Graph Replay**: disk-backed `ITimingCache` across builds/processes (`CONVERTERS_ABI = "9"`), non-default stream capture via `tp.cuda.CUDAGraph`, and `weakref` + `(data_ptr, _version)` copy elision for unchanged live tensors.
- **Dynamic Shapes & Profile Guard**: `IShapeLayer`-driven lowering across broadcasting, `rms_norm`, `layer_norm`, `matmul`/`linear`/`bmm`/`addmm`, `flatten`, `squeeze`, `unsqueeze`, `zeros_like`/`ones_like`, `stack`, `rotary_embedding`, and causal `scaled_dot_product_attention` — plus `fallback_out_of_range=True`.
- **LLM, Vision & Q/DQ Converters**: `scaled_dot_product_attention` (dynamic causal mask, bool/float `attn_mask`, `scale`, `enable_gqa`), interleaved `rotary_embedding` (with `position_offset`), `rms_norm` (FP32 variance), `group_norm`/`instance_norm` (`add_normalization_v2` + TRT 10 fallback), `embedding`, `einsum`, `stack`, `bmm`, `addmm`, `masked_fill`, `split`, `chunk`, `quantize_per_tensor`, `dequantize_per_tensor`, and `fake_quantize_per_tensor_affine`.
- **Production Runtime API**: standalone AOT `Runner.save(path)` / `load_runner(path)`, VRAM-sharing `Runner.fork_context()`, `Runner.refit(weights)`, `Runner.explain()`, `Runner.benchmark(...)`, and `calibrate_callable(...)`.

## Performance

Reproducible via [`benchmarks/bench_transformer.py`](benchmarks/bench_transformer.py) on a full LLaMA-style Transformer block (`B=4, S=256, H=16, D=64, inter=2816`, stream-synchronized CUDA events; full tables in [`docs/benchmarks.md`](docs/benchmarks.md)):

| GPU / TRT | Mode | Latency | Speedup | Engine Size | CosSim |
| --- | --- | ---: | ---: | ---: | ---: |
| **RTX 5090** (`sm_120`, TRT 10.8, `cpp20+cg`) | `eager_fp32` | `0.7530 ms` | `1.00×` | — | `1.000000` |
| **RTX 5090** (`sm_120`, TRT 10.8, `cpp20+cg`) | `frozen_fp16` | `0.1334 ms` | **`5.65×`** | `25.37 MB` | `0.999993` |
| **RTX 5090** (`sm_120`, TRT 10.8, `cpp20+cg`) | `frozen_fp8` | `0.1108 ms` | **`6.80×`** | `12.59 MB` | `0.994667` |
| **RTX 5090** (`sm_120`, TRT 10.8, `cpp20+cg`) | `frozen_int8_smoothquant` | `0.0945 ms` | **`7.97×`** | `13.36 MB` | `0.997757` |
| **RTX 5090** (`sm_120`, TRT 10.8, `cpp20+cg`) | `frozen_nvfp4_prepacked` | **`0.0782 ms`** | **`9.62×`** | **`7.15 MB`** | `0.871914` |
| **RTX 3090** (`sm_86`, TRT 11.3, `py+cg`) | `eager_fp32` | `2.5416 ms` | `1.00×` | — | `1.000000` |
| **RTX 3090** (`sm_86`, TRT 11.3, `py+cg`) | `frozen_fp16` | `0.3657 ms` | **`6.95×`** | `24.72 MB` | `0.999985` |
| **RTX 3090** (`sm_86`, TRT 11.3, `py+cg`) | `frozen_int8_smoothquant` | **`0.2516 ms`** | **`10.10×`** | `13.16 MB` | `0.997883` |

## Options

Passed through `tp.compile(..., backend="tensorrt", options={...})`:

| Option | Default | Meaning |
| --- | --- | --- |
| `precision` | `"fp32"` | `"fp32"`, `"fp16"`, `"bf16"`, `"int8"`, `"fp8"`, or Blackwell `"fp4"` (NVFP4 block-16) |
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

## Install

```bash
pip install tensorplay tensorrt
pip install tensorplay-tensorrt
```

## Tests

```bash
pip install -e ".[dev]"
pytest tests/
```

Engine and numeric tests need a CUDA device and the `tensorrt` package and
skip when either is absent.

## License

Apache-2.0.
