"""Next-generation feature tests for tensorplay-tensorrt.

Covers:
- Strongly-typed BF16/FP16/INT8 Q/DQ lowering on TensorRT 10/11
- Dynamic-shape profiles across rms_norm, layer_norm, linear, matmul, SDPA
- LLM converters: scaled_dot_product_attention (causal, mask, GQA), embedding,
  bmm, addmm, stack, einsum
- Mixed TRT + eager fallback graph partitioning
- CUDA Graph capture and replay (preserving output independence)
- Refittable engine build flag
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


def _assert_tensorrt_used(compiled) -> None:
    tags = {
        getattr(entry, "_tensorplay_codegen", None)
        for entry in compiled._tensorplay_cache.values()
    }
    assert tags == {"tensorrt"}, f"expected tensorrt lowering, got {tags}"


def _run(model, *inputs, tmp_path, atol=1e-4, rtol=1e-4, **options):
    opts = {"cache_dir": str(tmp_path), "pass_through_build_failures": True}
    opts.update(options)
    compiled = tp.compile(model, backend="tensorrt", options=opts)
    got = compiled(*inputs)
    _assert_tensorrt_used(compiled)
    want = model(*inputs)
    assert tp.allclose(got, want, atol=atol, rtol=rtol), (
        f"tensorrt output diverged from eager: max_diff="
        f"{(got - want).abs().max().item()}"
    )
    return compiled, got


# --- structure ---------------------------------------------------------------


def test_new_settings_and_exports():
    from tensorplay_tensorrt import CompilationSettings, TensorRTSettings

    assert TensorRTSettings is CompilationSettings
    s = TensorRTSettings.from_kwargs(
        {
            "options": {
                "precision": "bf16",
                "quant_scales": {"x": 0.1},
                "tf32": False,
                "refit": True,
                "partition": True,
                "cuda_graph": True,
            }
        }
    )
    assert s.precision == "bf16"
    assert s.quant_scales == {"x": 0.1}
    assert s.tf32 is False
    assert s.refit is True
    assert s.partition is True
    assert s.cuda_graph is True

    with pytest.raises(ValueError, match="quant_scales"):
        TensorRTSettings.from_kwargs({"quant_scales": {"x": 0.0}})


def test_new_converters_registered():
    pytest.importorskip("tensorrt")
    from tensorplay_tensorrt.conversion import impl  # noqa: F401
    from tensorplay_tensorrt.conversion._converter_registry import CONVERTERS

    expected = {
        "rms_norm",
        "scaled_dot_product_attention",
        "embedding",
        "einsum",
        "stack",
        "bmm",
        "addmm",
        "quantize_per_tensor",
        "dequantize_per_tensor",
        "fake_quantize_per_tensor_affine",
    }
    missing = expected - set(CONVERTERS)
    assert not missing, f"missing converters: {missing}"


@gpu_and_trt
def test_bf16_constant_produces_true_bf16_tensor():
    import tensorrt as trt
    from tensorplay_tensorrt.conversion._conversion_context import ConversionContext
    from tensorplay_tensorrt.conversion.converter_utils import create_constant

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    ctx = ConversionContext(net, None, trt)
    t = create_constant(ctx, 1e-6, "eps", dtype=tp.bfloat16)
    assert t.dtype == trt.DataType.BF16


# --- dynamic shapes ----------------------------------------------------------


@gpu_and_trt
def test_dynamic_shapes_rms_norm_and_linear(tmp_path):
    w = tp.randn(16, device="cuda")

    def model(x, weight):
        return tp.nn.functional.rms_norm(x, (16,), weight, 1e-5)

    x_opt = tp.randn(4, 16, device="cuda")
    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "cache_dir": str(tmp_path),
            "pass_through_build_failures": True,
            "tf32": False,
            "dynamic_shapes": {"x": ((1, 16), (4, 16), (8, 16))},
        },
    )
    for b in (1, 4, 8):
        x = tp.randn(b, 16, device="cuda")
        got = compiled(x, w)
        want = model(x, w)
        assert tuple(got.shape) == (b, 16)
        assert tp.allclose(got, want, atol=1e-4, rtol=1e-4)
    _assert_tensorrt_used(compiled)


@gpu_and_trt
def test_dynamic_shapes_layer_norm_and_matmul(tmp_path):
    w = tp.randn(16, device="cuda")
    b_t = tp.randn(16, device="cuda")
    proj = tp.randn(16, 12, device="cuda")

    def model(x, weight, bias, p):
        y = tp.layer_norm(x, (16,), weight, bias, 1e-5)
        return tp.matmul(y, p)

    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "cache_dir": str(tmp_path),
            "pass_through_build_failures": True,
            "tf32": False,
            "dynamic_shapes": {"x": ((1, 16), (4, 16), (8, 16))},
        },
    )
    for batch in (1, 3, 8):
        x = tp.randn(batch, 16, device="cuda")
        got = compiled(x, w, b_t, proj)
        want = model(x, w, b_t, proj)
        assert tuple(got.shape) == (batch, 12)
        assert tp.allclose(got, want, atol=1e-4, rtol=1e-4)


@gpu_and_trt
def test_dynamic_shapes_sdpa_causal(tmp_path):
    def model(q, k, v):
        return tp.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "cache_dir": str(tmp_path),
            "pass_through_build_failures": True,
            "dynamic_shapes": {
                "q": ((1, 4, 2, 16), (2, 4, 6, 16), (2, 4, 12, 16)),
                "k": ((1, 4, 2, 16), (2, 4, 6, 16), (2, 4, 12, 16)),
                "v": ((1, 4, 2, 16), (2, 4, 6, 16), (2, 4, 12, 16)),
            },
        },
    )
    for b, s in ((1, 2), (2, 6), (2, 10)):
        q = tp.randn(b, 4, s, 16, device="cuda")
        k = tp.randn(b, 4, s, 16, device="cuda")
        v = tp.randn(b, 4, s, 16, device="cuda")
        got = compiled(q, k, v)
        want = model(q, k, v)
        assert tuple(got.shape) == (b, 4, s, 16)
        assert tp.allclose(got, want, atol=1e-4, rtol=1e-4)


# --- precision: BF16 & INT8 Q/DQ --------------------------------------------


@gpu_and_trt
def test_bf16_rms_norm_matches_eager(tmp_path):
    x = tp.randn(4, 16, device="cuda")
    w = tp.randn(16, device="cuda")
    _run(
        lambda a, wt: tp.nn.functional.rms_norm(a, (16,), wt, 1e-5),
        x,
        w,
        tmp_path=tmp_path,
        precision="bf16",
        atol=5e-2,
        rtol=5e-2,
    )


@gpu_and_trt
def test_int8_qdq_matmul_matches_eager(tmp_path):
    x = tp.randn(4, 16, device="cuda")
    w = tp.randn(16, 8, device="cuda")
    _run(
        lambda a, b: tp.matmul(a, b),
        x,
        w,
        tmp_path=tmp_path,
        precision="int8",
        atol=0.5,
        rtol=0.5,
    )


# --- LLM / tensor ops --------------------------------------------------------


@gpu_and_trt
def test_sdpa_variants_match_eager(tmp_path):
    q = tp.randn(2, 4, 6, 8, device="cuda")
    k = tp.randn(2, 4, 6, 8, device="cuda")
    v = tp.randn(2, 4, 6, 8, device="cuda")
    mask = tp.zeros(1, 1, 6, 6, device="cuda")
    bool_mask = tp.rand(1, 1, 6, 6, device="cuda") > 0.3

    _run(
        lambda a, b, c: tp.nn.functional.scaled_dot_product_attention(a, b, c),
        q,
        k,
        v,
        tmp_path=tmp_path,
    )
    _run(
        lambda a, b, c: tp.nn.functional.scaled_dot_product_attention(
            a, b, c, is_causal=True
        ),
        q,
        k,
        v,
        tmp_path=tmp_path,
    )
    _run(
        lambda a, b, c, m: tp.nn.functional.scaled_dot_product_attention(
            a, b, c, attn_mask=m
        ),
        q,
        k,
        v,
        mask,
        tmp_path=tmp_path,
    )
    _run(
        lambda a, b, c, m: tp.nn.functional.scaled_dot_product_attention(
            a, b, c, attn_mask=m
        ),
        q,
        k,
        v,
        bool_mask,
        tmp_path=tmp_path,
    )

    k_gqa = tp.randn(2, 2, 6, 8, device="cuda")
    v_gqa = tp.randn(2, 2, 6, 8, device="cuda")
    _run(
        lambda a, b, c: tp.nn.functional.scaled_dot_product_attention(
            a, b, c, enable_gqa=True
        ),
        q,
        k_gqa,
        v_gqa,
        tmp_path=tmp_path,
    )


@gpu_and_trt
def test_embedding_bmm_addmm_stack_einsum(tmp_path):
    idx = tp.zeros(2, 4, dtype=tp.int64, device="cuda")
    w = tp.randn(10, 8, device="cuda")
    _run(lambda i, wt: tp.nn.functional.embedding(i, wt), idx, w, tmp_path=tmp_path)
    _run(lambda wt, i: tp.embedding(wt, i), w, idx, tmp_path=tmp_path)

    a = tp.randn(2, 3, 4, device="cuda")
    b = tp.randn(2, 4, 5, device="cuda")
    _run(lambda x, y: tp.bmm(x, y), a, b, tmp_path=tmp_path)

    inp = tp.randn(3, 5, device="cuda")
    m1 = tp.randn(3, 4, device="cuda")
    m2 = tp.randn(4, 5, device="cuda")
    _run(
        lambda i, x, y: tp.addmm(i, x, y, beta=0.5, alpha=2.0),
        inp,
        m1,
        m2,
        tmp_path=tmp_path,
    )

    s1 = tp.randn(2, 4, device="cuda")
    s2 = tp.randn(2, 4, device="cuda")
    _run(lambda x, y: tp.stack([x, y], dim=1), s1, s2, tmp_path=tmp_path)
    _run(lambda x, y: tp.einsum("bik,bkj->bij", x, y), a, b, tmp_path=tmp_path)


# --- partitioning ------------------------------------------------------------


@gpu_and_trt
def test_graph_partitioning_mixed_ops(tmp_path):
    def model(x):
        y = tp.relu(x) + 1.0
        # cumsum is not a TRT converter -> triggers mixed partitioning
        z = tp.cumsum(y, dim=-1)
        return tp.sigmoid(z) * 2.0

    x = tp.randn(4, 8, device="cuda")
    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={"cache_dir": str(tmp_path), "pass_through_build_failures": True},
    )
    got = compiled(x)
    want = model(x)
    assert tp.allclose(got, want, atol=1e-4, rtol=1e-4)

    entries = list(compiled._tensorplay_cache.values())
    assert len(entries) == 1
    runner = entries[0]
    assert getattr(runner, "_tensorplay_codegen", None) == "tensorrt_partitioned"
    assert runner.stats["trt_nodes"] >= 2
    assert runner.stats["fallback_nodes"] >= 1
    assert runner.stats["num_engines"] >= 1


# --- CUDA Graph & refit ------------------------------------------------------


@gpu_and_trt
def test_cuda_graph_replay_and_output_independence(tmp_path):
    def model(a, b):
        return tp.relu(a + b) * 2.0

    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "cache_dir": str(tmp_path),
            "pass_through_build_failures": True,
            "cuda_graph": True,
        },
    )
    x1 = tp.randn(4, 8, device="cuda")
    y1 = tp.randn(4, 8, device="cuda")
    out1 = compiled(x1, y1)
    assert tp.allclose(out1, model(x1, y1), atol=1e-4, rtol=1e-4)

    x2 = tp.randn(4, 8, device="cuda") + 3.0
    y2 = tp.randn(4, 8, device="cuda") - 2.0
    out2 = compiled(x2, y2)
    assert tp.allclose(out2, model(x2, y2), atol=1e-4, rtol=1e-4)
    # Earlier result must not be aliased or overwritten by the replay buffer.
    assert tp.allclose(out1, model(x1, y1), atol=1e-4, rtol=1e-4)
    _assert_tensorrt_used(compiled)


@gpu_and_trt
def test_refit_flag_builds_and_runs(tmp_path):
    x = tp.randn(4, 8, device="cuda")
    _run(
        lambda a: tp.relu(a) * 2.0 + 1.0,
        x,
        tmp_path=tmp_path,
        refit=True,
    )
