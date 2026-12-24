#!/usr/bin/env python3
"""Reproducible LLaMA-style Transformer Block benchmark for tensorplay-tensorrt.

Compares TensorPlay eager FP32 against TensorRT strongly-typed precisions
(FP16, BF16, INT8+SmoothQuant, FP8, and Blackwell pre-packed 4-bit NVFP4)
with offline weight folding, persistent timing cache, and C++20 native
CUDA Graph replay (falling back cleanly to Python CUDA Graph when C++ headers
are absent).

Usage:
    python benchmarks/bench_transformer.py
    python benchmarks/bench_transformer.py --batch 4 --seq 256 --heads 16 --head-dim 64 --inter 2816
"""

from __future__ import annotations

import argparse
import tempfile

import numpy as np
import tensorplay as tp
import tensorrt as trt

from tensorplay_tensorrt import QuantSpec, cpp_runtime_available


def _build_block(b: int, h: int, s: int, d: int, inter: int):
    hidden = h * d
    sc = 1.0 / (hidden**0.5)
    pos = tp.arange(s, device="cuda").float().unsqueeze(1)
    freq = tp.exp(
        tp.arange(0, d // 2, device="cuda").float() * (-np.log(10000.0) / (d // 2))
    ).unsqueeze(0)
    cos = tp.cos(pos * freq)
    sin = tp.sin(pos * freq)

    args = (
        tp.randn(b, s, hidden, device="cuda") * 0.1,
        tp.ones(hidden, device="cuda"),
        tp.randn(hidden, hidden, device="cuda") * sc,
        tp.randn(hidden, hidden, device="cuda") * sc,
        tp.randn(hidden, hidden, device="cuda") * sc,
        tp.randn(hidden, hidden, device="cuda") * sc,
        cos,
        sin,
        tp.ones(hidden, device="cuda"),
        tp.randn(inter, hidden, device="cuda") * sc,
        tp.randn(inter, hidden, device="cuda") * sc,
        tp.randn(hidden, inter, device="cuda") * (1.0 / (inter**0.5)),
    )
    weight_names = (
        "rw1",
        "q_w",
        "k_w",
        "v_w",
        "o_w",
        "c",
        "sn",
        "rw2",
        "g_w",
        "u_w",
        "d_w",
    )

    def block(x, rw1, q_w, k_w, v_w, o_w, c, sn, rw2, g_w, u_w, d_w):
        res = x
        nx = tp.nn.functional.rms_norm(x, (hidden,), rw1, 1e-5)
        q = tp.linear(nx, q_w, None).view(b, s, h, d).permute(0, 2, 1, 3)
        k = tp.linear(nx, k_w, None).view(b, s, h, d).permute(0, 2, 1, 3)
        v = tp.linear(nx, v_w, None).view(b, s, h, d).permute(0, 2, 1, 3)
        q = tp.rotary_embedding(q, c, sn)
        k = tp.rotary_embedding(k, c, sn)
        attn = tp.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.permute(0, 2, 1, 3).reshape(b, s, hidden)
        x = res + tp.linear(attn, o_w, None)
        res2 = x
        nx2 = tp.nn.functional.rms_norm(x, (hidden,), rw2, 1e-5)
        mlp = tp.linear(
            tp.nn.functional.silu(tp.linear(nx2, g_w, None))
            * tp.linear(nx2, u_w, None),
            d_w,
            None,
        )
        return res2 + mlp

    return block, args, weight_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark tensorplay-tensorrt")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--inter", type=int, default=2816)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=100)
    args_cli = parser.parse_args()

    cap = tp.cuda.get_device_capability(0)
    has_cpp = cpp_runtime_available()
    print(
        f"GPU: {tp.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | "
        f"TensorRT: {trt.__version__} | C++20 runtime: {has_cpp}",
        flush=True,
    )
    print(
        f"Shape: B={args_cli.batch}, S={args_cli.seq}, H={args_cli.heads}, "
        f"D={args_cli.head_dim}, hidden={args_cli.heads * args_cli.head_dim}, "
        f"inter={args_cli.inter}",
        flush=True,
    )

    block, args, weight_names = _build_block(
        args_cli.batch,
        args_cli.heads,
        args_cli.seq,
        args_cli.head_dim,
        args_cli.inter,
    )
    want = block(*args)

    for _ in range(args_cli.warmup):
        block(*args)
    tp.cuda.synchronize()
    st, ed = tp.cuda.Event(enable_timing=True), tp.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(args_cli.iters):
        block(*args)
    ed.record()
    tp.cuda.synchronize()
    eager_ms = st.elapsed_time(ed) / float(args_cli.iters)

    print(
        f"\n{'Mode':<26} {'Latency':>10} {'Speedup':>9} {'Engine':>9} "
        f"{'RelErr':>9} {'CosSim':>10} {'Runtime':>10}",
        flush=True,
    )
    print("-" * 92, flush=True)
    print(
        f"{'eager_fp32':<26} {eager_ms:>8.4f}ms {'1.00x':>9} {'-':>9} "
        f"{'-':>9} {'1.000000':>10} {'eager':>10}",
        flush=True,
    )

    modes: list[tuple[str, dict]] = [
        (
            "frozen_fp16",
            {
                "precision": "fp16",
                "freeze_weights": weight_names,
                "cpp_runtime": has_cpp,
                "cuda_graph": True,
            },
        ),
        (
            "frozen_bf16",
            {
                "precision": "bf16",
                "freeze_weights": weight_names,
                "cpp_runtime": has_cpp,
                "cuda_graph": True,
            },
        ),
        (
            "frozen_int8_smoothquant",
            {
                "quant_spec": QuantSpec.int8_smoothquant(freeze_weights=weight_names),
                "cpp_runtime": has_cpp,
                "cuda_graph": True,
            },
        ),
    ]
    if cap >= (8, 9):
        modes.append(
            (
                "frozen_fp8",
                {
                    "quant_spec": QuantSpec.fp8(freeze_weights=weight_names),
                    "cpp_runtime": has_cpp,
                    "cuda_graph": True,
                },
            )
        )
    if cap >= (10, 0) and hasattr(trt.DataType, "FP4"):
        modes.append(
            (
                "frozen_nvfp4_prepacked",
                {
                    "quant_spec": QuantSpec.nvfp4(freeze_weights=weight_names),
                    "cpp_runtime": has_cpp,
                    "cuda_graph": True,
                },
            )
        )

    tmp = tempfile.mkdtemp(prefix="tp_trt_bench_")
    for label, opts in modes:
        full_opts = {
            "cache_dir": f"{tmp}/{label}",
            "timing_cache": True,
            "pass_through_build_failures": True,
        }
        full_opts.update(opts)
        try:
            compiled = tp.compile(block, backend="tensorrt", options=full_opts)
            got = compiled(*args)
            diff = (got - want).abs()
            rel_err = (diff.mean() / want.abs().mean()).item()
            cos_sim = ((got * want).sum() / (got.norm() * want.norm())).item()
            runner = next(iter(compiled._tensorplay_cache.values()))
            info = runner.explain()
            ms = runner.benchmark(
                *args, warmup=args_cli.warmup, iters=args_cli.iters
            )["trt_ms"]
            eng_mb = info["engine"]["engine_bytes"] / (1024 * 1024)
            rt_tag = "cpp20+cg" if info.get("cpp_runtime") else "py+cg"
            print(
                f"{label:<26} {ms:>8.4f}ms {eager_ms / ms:>8.2f}x "
                f"{eng_mb:>7.2f}MB {rel_err:>8.3%} {cos_sim:>10.6f} {rt_tag:>10}",
                flush=True,
            )
        except Exception as exc:
            print(f"{label:<26} ERROR: {exc}", flush=True)


if __name__ == "__main__":
    main()
