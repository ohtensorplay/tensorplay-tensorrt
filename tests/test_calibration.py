"""PTQ calibration and observability tests for tensorplay-tensorrt."""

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


def test_calibration_settings_validation():
    from tensorplay_tensorrt import CompilationSettings

    s = CompilationSettings.from_kwargs(
        {"options": {"calibrate": True, "calibration_percentile": 99.9}}
    )
    assert s.calibrate is True
    assert s.calibration_percentile == 99.9

    with pytest.raises(ValueError, match="calibration_percentile"):
        CompilationSettings(calibration_percentile=0.0)
    with pytest.raises(ValueError, match="calibration_percentile"):
        CompilationSettings(calibration_percentile=101.0)


@gpu_and_trt
def test_calibrate_callable_records_intermediate_nodes():
    from tensorplay_tensorrt import calibrate_callable

    def model(x, w):
        h = tp.nn.functional.rms_norm(x, (16,), None, 1e-5)
        return tp.matmul(h, w)

    x1 = tp.randn(4, 16, device="cuda") * 2.0
    w = tp.randn(16, 8, device="cuda") * 0.05
    scales = calibrate_callable(model, [(x1, w)], precision="int8")
    assert "x" in scales and "w" in scales
    assert len(scales) >= 4
    # Weight scale should reflect small Xavier weight range (~0.1 / 127), not 1/127.
    assert scales["w"] < 0.005


@gpu_and_trt
def test_auto_calibrated_int8_beats_uncalibrated_accuracy(tmp_path):
    x = tp.randn(16, 64, device="cuda") * 0.2
    w1 = tp.randn(64, 64, device="cuda") * 0.03
    w2 = tp.randn(64, 32, device="cuda") * 0.03

    def model(a, m1, m2):
        h = tp.nn.functional.silu(tp.matmul(a, m1))
        return tp.matmul(h, m2)

    want = model(x, w1, w2)
    c_uncal = tp.compile(
        model,
        backend="tensorrt",
        options={
            "precision": "int8",
            "calibrate": False,
            "cache_dir": str(tmp_path / "uncal"),
            "pass_through_build_failures": True,
        },
    )
    c_cal = tp.compile(
        model,
        backend="tensorrt",
        options={
            "precision": "int8",
            "calibrate": True,
            "cache_dir": str(tmp_path / "cal"),
            "pass_through_build_failures": True,
        },
    )
    err_uncal = ((c_uncal(x, w1, w2) - want).abs().mean() / want.abs().mean()).item()
    err_cal = ((c_cal(x, w1, w2) - want).abs().mean() / want.abs().mean()).item()
    print(f"\n[CAL] INT8 rel_err uncalibrated={err_uncal:.4%} vs calibrated={err_cal:.4%}")
    assert err_cal < err_uncal
    assert err_cal < 0.05


@gpu_and_trt
def test_partitioned_runner_report_observability(tmp_path):
    def model(x):
        y = tp.relu(x) + 1.0
        z = tp.cumsum(y, dim=-1)
        return tp.sigmoid(z) * 2.0

    x = tp.randn(4, 8, device="cuda")
    compiled = tp.compile(
        model,
        backend="tensorrt",
        options={"cache_dir": str(tmp_path), "pass_through_build_failures": True},
    )
    _ = compiled(x)
    runner = next(iter(compiled._tensorplay_cache.values()))
    report = runner.report_observability(service="test-part")
    assert report["stats"]["trt_nodes"] >= 2
    assert report["stats"]["fallback_nodes"] >= 1
