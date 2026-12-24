# Benchmarks

All numbers below are reproducible directly with the bundled script:

```bash
python benchmarks/bench_transformer.py --batch 4 --seq 256 --heads 16 --head-dim 64 --inter 2816
```

Workload: full LLaMA-style Transformer block (`RMSNorm -> QKV Linear -> RoPE -> Causal SDPA -> O-Proj -> Residual -> RMSNorm -> SwiGLU MLP -> Residual`), timed with stream-synchronized CUDA events (`warmup=15`, `iters=100`).

## NVIDIA GeForce RTX 5090 (Blackwell `sm_120`, TensorRT `10.8.0.40`, `cpp20+cg`)

| Mode | Latency | Speedup vs Eager FP32 | Engine Size | Mean RelErr | Cosine Sim | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `eager_fp32` | `0.7530 ms` | `1.00×` | — | — | `1.000000` | eager |
| `frozen_fp16` | `0.1334 ms` | `5.65×` | `25.37 MB` | `0.388%` | `0.999993` | `cpp20+cg` |
| `frozen_bf16` | `0.1704 ms` | `4.42×` | `25.40 MB` | `1.030%` | `0.999947` | `cpp20+cg` |
| `frozen_fp8` | `0.1108 ms` | `6.80×` | `12.59 MB` | `10.334%` | `0.994667` | `cpp20+cg` |
| `frozen_int8_smoothquant` | `0.0945 ms` | **`7.97×`** | `13.36 MB` | `6.703%` | **`0.997757`** | `cpp20+cg` |
| `frozen_nvfp4_prepacked` | **`0.0782 ms`** | **`9.62×`** | **`7.15 MB`** | `50.742%` | `0.871914` | `cpp20+cg` |

> Notes on `frozen_nvfp4_prepacked`: offline E2M1 4-bit + E4M3 FP8 block-16 bit-packing shrinks the serialized engine by **3.55×** (`25.37 MB → 7.15 MB`) and hits **`0.0782 ms` (`9.62×`)** on Blackwell `sm_120`. Single-layer `1024×1024×2816` NVFP4 GEMM measures `0.0120 ms` / `1.60 MB` / `CosSim = 0.990981`; multi-layer random-weight Transformer blocks exhibit higher cumulative 4-bit noise without QAT/AWQ calibration.

## NVIDIA GeForce RTX 3090 (Ampere `sm_86`, TensorRT `11.3.0.99`, `py+cg`)

| Mode | Latency | Speedup vs Eager FP32 | Engine Size | Mean RelErr | Cosine Sim | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `eager_fp32` | `2.5416 ms` | `1.00×` | — | — | `1.000000` | eager |
| `frozen_fp16` | `0.3657 ms` | `6.95×` | `24.72 MB` | `0.543%` | `0.999985` | `py+cg` |
| `frozen_bf16` | `0.5669 ms` | `4.48×` | `24.66 MB` | `1.032%` | `0.999947` | `py+cg` |
| `frozen_int8_smoothquant` | **`0.2516 ms`** | **`10.10×`** | **`13.16 MB`** | `6.520%` | **`0.997883`** | `py+cg` |

## Cross-Stack Micro-Benchmarks

- **RTX 5090 decode-sized Transformer block (`B=2, S=64, H=8, D=64`, FP16 + CUDA Graph)**: `0.0470 ms` vs `0.2006 ms` eager (**`4.27×`**).
- **PTQ auto-calibration on 2-layer MLP (INT8, RTX 3090)**: mean relative error reduced from `60.08%` (uncalibrated) to **`1.68%`** (**`35.7×`** error reduction).
- **`megaInfer` embodied locomotion actor AOT export** (zero ONNX detour, single-input `policy.engine`): `24 KB` binary, golden parity `max_abs_err = 0.000206`.
