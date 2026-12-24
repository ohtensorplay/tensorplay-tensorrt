"""Next-generation tests proving capabilities beyond basic TRT backends.

Covers:
- Persistent disk-backed TensorRT timing cache across distinct builds
- DAG-aware cycle-free cross-branch merging & ``min_block_size`` filtering
- Structured ``explain()`` reports on both Runner and PartitionedRunner
- Native interleaved ``rotary_embedding`` (static + dynamic + position_offset)
- Native fused ``group_norm`` (``add_normalization_v2``)
- ``masked_fill``, ``split``, and ``chunk`` converters
- Profile-range guard with seamless out-of-range fallback
- Standalone AOT ``save()`` / ``load_runner()`` without re-tracing
- Concurrent ``fork_context()`` sharing one deserialized engine
- ``benchmark()`` CUDA-Event latency measurement on a full Transformer block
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


def _get_runner(compiled):
    entries = list(compiled._tensorplay_cache.values())
    assert len(entries) == 1
    return entries[0]


# --- structure ---------------------------------------------------------------


def test_v02_settings_and_exports():
    from tensorplay_tensorrt import (
        __version__,
        CompilationSettings,
        Runner,
        load_runner,
        save_engine_artifact,
        load_engine_artifact,
    )

    assert __version__ == "0.4.0"
    assert Runner is not None and load_runner is not None
    assert save_engine_artifact is not None and load_engine_artifact is not None

    s = CompilationSettings.from_kwargs(
        {
            "options": {
                "timing_cache": True,
                "optimization_level": 3,
                "min_block_size": 2,
                "direct_io": True,
                "hardware_compatible": False,
                "weight_streaming": False,
                "fallback_out_of_range": True,
            }
        }
    )
    assert s.optimization_level == 3
    assert s.min_block_size == 2
    assert s.direct_io is True

    with pytest.raises(ValueError, match="min_block_size"):
        CompilationSettings(min_block_size=0)
    with pytest.raises(ValueError, match="optimization_level"):
        CompilationSettings(optimization_level=9)


# --- timing cache & AOT export / fork / explain ------------------------------


@gpu_and_trt
def test_timing_cache_persisted_and_aot_roundtrip(tmp_path):
    cache_dir = tmp_path / "cache"
    aot_path = tmp_path / "exported" / "mlp"

    def model(x, w):
        return tp.relu(tp.matmul(x, w))

    x = tp.randn(4, 16, device="cuda")
    w = tp.randn(16, 8, device="cuda")

    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "cache_dir": str(cache_dir),
            "timing_cache": True,
            "optimization_level": 2,
            "tf32": False,
            "pass_through_build_failures": True,
        },
    )
    want = model(x, w)
    got = compiled(x, w)
    assert tp.allclose(got, want, atol=1e-4, rtol=1e-4)

    # Persistent timing cache must exist on disk.
    t_caches = list(cache_dir.glob("timing_*.cache"))
    assert len(t_caches) == 1 and t_caches[0].stat().st_size > 0

    runner = _get_runner(compiled)
    info = runner.explain()
    assert info["backend"] == "tensorrt"
    assert info["engine"]["engine_bytes"] > 0

    # AOT save + reload without re-tracing or re-building.
    from tensorplay_tensorrt import load_runner

    eng_path, meta_path = runner.save(str(aot_path))
    reloaded = load_runner(eng_path)
    assert tp.allclose(reloaded(x, w), want, atol=1e-4, rtol=1e-4)

    # Concurrent fork shares the same ICudaEngine instance.
    forked = reloaded.fork_context()
    assert forked._plan.engine is reloaded._plan.engine
    assert tp.allclose(forked(x, w), want, atol=1e-4, rtol=1e-4)


# --- DAG partitioner v2: cross-branch merge & min_block_size -----------------


@gpu_and_trt
def test_dag_partitioner_cross_branch_merge_and_explain(tmp_path):
    # Two independent TRT branches around an unrelated fallback node (cumsum):
    # DAG clustering merges both branches into ONE TRT engine instead of two!
    def model(x, y):
        b1 = tp.relu(x) + 1.0
        fb = tp.cumsum(y, dim=-1)
        b2 = tp.sigmoid(x) * 2.0
        return (b1 + b2) + fb

    x = tp.randn(4, 8, device="cuda")
    y = tp.randn(4, 8, device="cuda")
    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "cache_dir": str(tmp_path),
            "min_block_size": 1,
            "pass_through_build_failures": True,
        },
    )
    got = compiled(x, y)
    want = model(x, y)
    assert tp.allclose(got, want, atol=1e-4, rtol=1e-4)

    runner = _get_runner(compiled)
    assert runner._tensorplay_codegen == "tensorrt_partitioned"
    report = runner.explain()
    assert report["stats"]["fallback_nodes"] >= 1
    assert report["stats"]["trt_nodes"] >= 4
    # b1 and b2 have identical fallback ancestors (), so DAG partitioner merges them!
    assert any(
        seg["kind"] == "tensorrt" and seg["num_nodes"] >= 4
        for seg in report["segments"]
    ), f"expected cross-branch merged TRT engine, got {report}"


@gpu_and_trt
def test_partitioner_min_block_size_filters_tiny_island(tmp_path):
    # Single-node TRT island (relu) before fallback (cumsum) should be demoted
    # when min_block_size=2, while the larger 2-node tail stays in TRT.
    def model(x):
        a = tp.relu(x)
        b = tp.cumsum(a, dim=-1)
        return tp.sigmoid(b) * 2.0

    x = tp.randn(4, 8, device="cuda")
    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "cache_dir": str(tmp_path),
            "min_block_size": 2,
            "pass_through_build_failures": True,
        },
    )
    assert tp.allclose(compiled(x), model(x), atol=1e-4, rtol=1e-4)
    runner = _get_runner(compiled)
    assert runner.stats["num_engines"] == 1
    assert runner.stats["trt_nodes"] == 2
    assert runner.stats["fallback_nodes"] == 2


# --- RoPE, fused GroupNorm, masked_fill, split, chunk ------------------------


@gpu_and_trt
def test_rotary_embedding_static_and_dynamic(tmp_path):
    cos = tp.randn(16, 8, device="cuda")
    sin = tp.randn(16, 8, device="cuda")

    def model(x, c, s):
        return tp.rotary_embedding(x, c, s, position_offset=2)

    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "cache_dir": str(tmp_path),
            "pass_through_build_failures": True,
            "dynamic_shapes": {"x": ((1, 4, 2, 16), (2, 4, 6, 16), (2, 4, 12, 16))},
        },
    )
    for b, s in ((1, 2), (2, 6), (2, 10)):
        x = tp.randn(b, 4, s, 16, device="cuda")
        got = compiled(x, cos, sin)
        want = model(x, cos, sin)
        assert tuple(got.shape) == (b, 4, s, 16)
        assert tp.allclose(got, want, atol=1e-4, rtol=1e-4)


@gpu_and_trt
def test_group_norm_v2_matches_eager(tmp_path):
    x = tp.randn(2, 8, 6, 6, device="cuda")
    w = tp.randn(8, device="cuda")
    b = tp.randn(8, device="cuda")

    def model(inp, wt, bs):
        return tp.nn.functional.group_norm(inp, 4, wt, bs, 1e-5)

    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={"cache_dir": str(tmp_path), "pass_through_build_failures": True},
    )
    got = compiled(x, w, b)
    want = model(x, w, b)
    assert tp.allclose(got, want, atol=1e-4, rtol=1e-4)


@gpu_and_trt
def test_masked_fill_split_chunk(tmp_path):
    x = tp.randn(4, 6, device="cuda")
    mask = tp.rand(4, 6, device="cuda") > 0.5

    def model(a, m):
        filled = a.masked_fill(m, -10.0)
        p0, p1 = tp.split(filled, 3, dim=-1)
        c0, c1 = tp.chunk(p0 + p1, 2, dim=0)
        return tp.cat([c0, c1], dim=0)

    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={"cache_dir": str(tmp_path), "pass_through_build_failures": True},
    )
    got = compiled(x, mask)
    want = model(x, mask)
    assert tp.allclose(got, want, atol=1e-4, rtol=1e-4)


# --- profile out-of-range fallback -------------------------------------------


@gpu_and_trt
def test_out_of_range_dynamic_shape_falls_back(tmp_path):
    def model(x):
        return tp.relu(x) * 2.0 + 1.0

    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={
            "cache_dir": str(tmp_path),
            "pass_through_build_failures": True,
            "fallback_out_of_range": True,
            "dynamic_shapes": {"x": ((2, 8), (4, 8), (6, 8))},
        },
    )
    x_in = tp.randn(4, 8, device="cuda")
    assert tp.allclose(compiled(x_in), model(x_in), atol=1e-4, rtol=1e-4)
    runner = _get_runner(compiled)

    # Call Runner directly with batch=10 (outside [2, 6]): must NOT crash!
    x_oob = tp.randn(10, 8, device="cuda")
    got_oob = runner(x_oob)
    assert tuple(got_oob.shape) == (10, 8)
    assert tp.allclose(got_oob, model(x_oob), atol=1e-4, rtol=1e-4)
    assert runner.explain()["oob_fallbacks"] == 1


# --- Transformer block benchmark ---------------------------------------------


@gpu_and_trt
def test_transformer_block_fp16_cuda_graph_benchmark(tmp_path):
    b, h, s, d = 2, 8, 64, 64
    hidden = h * d
    inter = hidden * 2

    scale = 1.0 / (hidden ** 0.5)
    rms_w1 = tp.randn(hidden, device="cuda")
    wq = tp.randn(hidden, hidden, device="cuda") * scale
    wk = tp.randn(hidden, hidden, device="cuda") * scale
    wv = tp.randn(hidden, hidden, device="cuda") * scale
    wo = tp.randn(hidden, hidden, device="cuda") * scale
    cos = tp.randn(s, d // 2, device="cuda")
    sin = tp.randn(s, d // 2, device="cuda")
    rms_w2 = tp.randn(hidden, device="cuda")
    wg = tp.randn(inter, hidden, device="cuda") * scale
    wu = tp.randn(inter, hidden, device="cuda") * scale
    wd = tp.randn(hidden, inter, device="cuda") * (1.0 / (inter ** 0.5))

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
        mlp = tp.linear(tp.nn.functional.silu(tp.linear(nx2, g_w, None)) * tp.linear(nx2, u_w, None), d_w, None)
        return res2 + mlp

    x = tp.randn(b, s, hidden, device="cuda") * 0.1
    args = (x, rms_w1, wq, wk, wv, wo, cos, sin, rms_w2, wg, wu, wd)

    compiled = tp.compile(
        block,
        backend="tensorrt",
        options={
            "cache_dir": str(tmp_path),
            "precision": "fp16",
            "cuda_graph": True,
            "timing_cache": True,
            "pass_through_build_failures": True,
        },
    )
    want = block(*args)
    got = compiled(*args)
    assert tp.allclose(got, want, atol=5e-2, rtol=5e-2)

    runner = _get_runner(compiled)
    stats = runner.benchmark(*args, warmup=10, iters=30)
    print(f"\n[BENCH] Transformer Block FP16+CUDAGraph: {stats}")
    assert stats["trt_ms"] > 0 and stats["eager_ms"] > 0
