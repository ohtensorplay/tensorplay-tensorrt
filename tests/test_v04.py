"""v0.4.0 next-generation architecture tests.

Covers:
- Declarative QuantSpec presets (nvfp4, fp8, int8_smoothquant)
- Offline weight constant folding (freeze_weights) + genuine in-place Runner.refit()
- TRT <-> Stax hybrid co-compilation (hybrid_mode="trt_stax_llm")
- Optional C++20 native TensorRT runtime binding (graceful fallback when headers absent)
"""

import pytest

import tensorplay as tp


def _has_trt():
    try:
        import tensorrt  # noqa: F401

        return True
    except ImportError:
        return False


gpu_and_trt = pytest.mark.skipif(
    not (_has_trt() and tp.cuda.is_available()),
    reason="needs tensorrt and a CUDA device",
)


def test_quant_spec_presets_and_settings():
    from tensorplay_tensorrt import CompilationSettings, QuantSpec

    s_fp4 = CompilationSettings.from_kwargs(
        {"options": {"quant_spec": QuantSpec.nvfp4(freeze_weights=("w",))}}
    )
    assert s_fp4.precision == "fp4"
    assert s_fp4.freeze_weights == ("w",)

    s_sq = CompilationSettings.from_kwargs(
        {"options": {"quant_spec": QuantSpec.int8_smoothquant(alpha=0.6)}}
    )
    assert s_sq.precision == "int8"
    assert s_sq.smooth_quant is True
    assert s_sq.smooth_quant_alpha == 0.6

    s_hyb = CompilationSettings.from_kwargs(
        {"options": {"hybrid_mode": "trt_stax_llm", "cpp_runtime": True}}
    )
    assert "scaled_dot_product_attention" in s_hyb.effective_stax_ops()
    assert s_hyb.effective_fallback_backend() == "stax"
    assert s_hyb.cpp_runtime is True


@gpu_and_trt
def test_freeze_weights_and_genuine_inplace_refit(tmp_path):
    x = tp.randn(4, 16, device="cuda")
    w1 = tp.randn(8, 16, device="cuda") * 0.2
    w2 = tp.randn(8, 16, device="cuda") * 0.2

    def model(a, weight):
        return tp.relu(tp.linear(a, weight, None))

    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "precision": "fp16",
            "freeze_weights": ("weight",),
            "refit": True,
            "cuda_graph": True,
            "cache_dir": str(tmp_path),
            "pass_through_build_failures": True,
        },
    )
    out1 = compiled(x, w1)
    want1 = model(x, w1)
    assert tp.allclose(out1, want1, atol=2e-2, rtol=2e-2)

    runner = next(iter(compiled._tensorplay_cache.values()))
    meta = runner.explain()["engine"]
    assert meta["frozen_weight_names"] == ["weight"]
    assert meta["input_names"] == ["a"]

    # Hot-swap the frozen weight IN PLACE without rebuilding the engine!
    assert runner.refit({"weight": w2}) is True
    out2 = runner(x)
    want2 = model(x, w2)
    assert tp.allclose(out2, want2, atol=2e-2, rtol=2e-2)
    assert not tp.allclose(out2, out1, atol=1e-2, rtol=1e-2)


@gpu_and_trt
def test_trt_stax_llm_hybrid_cocompilation(tmp_path):
    b, h, s, d = 2, 4, 16, 16
    hidden = h * d
    x = tp.randn(b, s, hidden, device="cuda") * 0.2
    wq = tp.randn(hidden, hidden, device="cuda") * 0.1
    wk = tp.randn(hidden, hidden, device="cuda") * 0.1
    wv = tp.randn(hidden, hidden, device="cuda") * 0.1
    wo = tp.randn(hidden, hidden, device="cuda") * 0.1

    def attn_block(inp, qw, kw, vw, ow):
        q = tp.linear(inp, qw, None).view(b, s, h, d).permute(0, 2, 1, 3)
        k = tp.linear(inp, kw, None).view(b, s, h, d).permute(0, 2, 1, 3)
        v = tp.linear(inp, vw, None).view(b, s, h, d).permute(0, 2, 1, 3)
        a = tp.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.permute(0, 2, 1, 3).reshape(b, s, hidden)
        return inp + tp.linear(a, ow, None)

    compiled = tp.compile(
        attn_block,
        backend="tensorrt",
        options={
            "precision": "fp16",
            "hybrid_mode": "trt_stax_llm",
            "cache_dir": str(tmp_path),
            "pass_through_build_failures": True,
        },
    )
    got = compiled(x, wq, wk, wv, wo)
    want = attn_block(x, wq, wk, wv, wo)
    assert tp.allclose(got, want, atol=3e-2, rtol=3e-2)

    runner = next(iter(compiled._tensorplay_cache.values()))
    assert runner._tensorplay_codegen == "tensorrt_partitioned"
    report = runner.explain()
    assert report["stats"]["trt_nodes"] >= 6
    assert report["stats"]["stax_nodes"] >= 1
    assert report["stats"]["num_engines"] >= 2


def test_nvfp4_bit_packing_roundtrip():
    import numpy as np
    from tensorplay_tensorrt.conversion.nvfp4 import (
        decode_fp8_e4m3,
        encode_fp8_e4m3,
        pack_nvfp4_block16,
    )

    vals = np.array([-448.0, -3.5, -0.015625, 0.0, 0.25, 1.5, 12.0, 240.0], dtype=np.float32)
    dec = decode_fp8_e4m3(encode_fp8_e4m3(vals))
    assert np.allclose(dec, vals, rtol=0.15, atol=1e-3)

    w = (np.random.default_rng(0).standard_normal((32, 64)) * 0.05).astype(np.float32)
    packed, scales_u8, g_scale = pack_nvfp4_block16(w)
    assert packed.shape == (32, 32) and packed.dtype == np.uint8
    assert scales_u8.shape == (32, 4) and scales_u8.dtype == np.uint8
    assert g_scale > 0.0
