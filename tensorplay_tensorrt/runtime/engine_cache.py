"""Engine build, serialization, timing cache, and AOT save/load.

Features:
- Content-addressed disk cache for serialized engines (atomic writes).
- Persistent disk-backed TensorRT ``ITimingCache`` across builds/processes.
- Strongly-typed TensorRT 10/11 networks with weakly-typed TRT 10 fallback.
- ``builder_optimization_level``, ``direct_io``, ``hardware_compatible``,
  ``weight_streaming``, ``refit``, and ``tf32`` builder knobs.
- Standalone AOT ``save_engine_artifact`` / ``load_engine_artifact`` helpers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any, Callable

from ..conversion import Interpreter
from ..conversion._trt import _trt, _trt_logger

__all__ = [
    "EnginePlan",
    "build_engine",
    "load_engine_artifact",
    "save_engine_artifact",
]

log = logging.getLogger(__name__)


# Bump when converter lowering changes so engines built by an older
# conversion surface are never replayed against a graph they were not
# lowered for.
CONVERTERS_ABI = "11"


def _dtype_map(trt: Any) -> dict[Any, Any]:
    from tensorplay import bfloat16, bool as tp_bool, float16, float32, int32, int64

    mapping: dict[Any, Any] = {
        trt.DataType.FLOAT: float32,
        trt.DataType.HALF: float16,
        trt.DataType.INT32: int32,
        trt.DataType.INT64: int64,
        trt.DataType.BOOL: tp_bool,
    }
    if hasattr(trt.DataType, "BF16"):
        mapping[trt.DataType.BF16] = bfloat16
    return mapping


def _dtype_to_str(dtype: Any) -> str:
    return str(dtype).rsplit(".", 1)[-1]


def _str_to_tp_dtype(name: str) -> Any:
    import tensorplay as tp

    return getattr(tp, name)


def _graph_key(
    graph_module: Any,
    example_inputs: list[Any],
    settings: Any,
    auto_scales: dict[str, float] | None = None,
    frozen_indices: list[int] | None = None,
) -> str:
    trt = _trt()
    digest = hashlib.sha256()
    digest.update(f"converters_abi={CONVERTERS_ABI}".encode())
    digest.update(str(graph_module.graph).encode())
    frozen_set = set(frozen_indices or ())
    for idx, sample in enumerate(example_inputs):
        digest.update(f"|{tuple(int(d) for d in sample.shape)}:{sample.dtype}".encode())
        if idx in frozen_set:
            # Include weight bytes digest so modified frozen weights rebuild cleanly.
            arr_b = sample.detach().float().cpu().numpy().tobytes()
            digest.update(b"|fw:")
            digest.update(hashlib.sha256(arr_b).digest())
    digest.update(f"|precision={settings.precision}".encode())
    digest.update(f"|workspace={settings.workspace_bytes}".encode())
    digest.update(f"|tf32={settings.tf32}".encode())
    digest.update(f"|refit={settings.refit}".encode())
    digest.update(f"|opt={settings.optimization_level}".encode())
    digest.update(f"|dio={settings.direct_io}".encode())
    digest.update(f"|hwc={settings.hardware_compatible}".encode())
    digest.update(f"|ws={settings.weight_streaming}".encode())
    digest.update(f"|fb={getattr(settings, 'fallback_backend', 'eager')}".encode())
    digest.update(f"|hm={getattr(settings, 'hybrid_mode', 'trt_only')}".encode())
    digest.update(f"|fw_cfg={getattr(settings, 'freeze_weights', False)}".encode())
    digest.update(f"|cal={getattr(settings, 'calibrate', True)}".encode())
    digest.update(f"|cpct={getattr(settings, 'calibration_percentile', 100.0)}".encode())
    digest.update(f"|sq={getattr(settings, 'smooth_quant', False)}".encode())
    digest.update(f"|sqa={getattr(settings, 'smooth_quant_alpha', 0.5)}".encode())
    if settings.dynamic_shapes:
        for k in sorted(settings.dynamic_shapes):
            digest.update(f"|dyn:{k}={settings.dynamic_shapes[k]}".encode())
    if settings.quant_scales:
        for k in sorted(settings.quant_scales):
            digest.update(f"|qscale:{k}={settings.quant_scales[k]}".encode())
    if auto_scales:
        for k in sorted(auto_scales):
            digest.update(f"|ascale:{k}={auto_scales[k]:.4g}".encode())
    digest.update(f"|trt={trt.__version__}".encode())
    return digest.hexdigest()


def _create_network(builder: Any, trt: Any) -> Any:
    flags = 0
    if hasattr(trt, "NetworkDefinitionCreationFlag"):
        st = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
        if st is not None:
            flags |= 1 << int(st)
    return builder.create_network(flags) if flags else builder.create_network()


def _timing_cache_path(settings: Any) -> str | None:
    if not getattr(settings, "timing_cache", True) or settings.cache_dir is None:
        return None
    trt = _trt()
    return os.path.join(settings.cache_dir, f"timing_{trt.__version__}.cache")


def _load_timing_cache(config: Any, settings: Any) -> Any:
    path = _timing_cache_path(settings)
    if path is None:
        return None
    blob = b""
    if os.path.exists(path):
        try:
            with open(path, "rb") as handle:
                blob = handle.read()
        except OSError:
            blob = b""
    try:
        cache = config.create_timing_cache(blob)
        config.set_timing_cache(cache, ignore_mismatch=True)
        return cache
    except Exception:
        log.debug("failed to load TensorRT timing cache", exc_info=True)
        return None


def _save_timing_cache(config: Any, settings: Any) -> None:
    path = _timing_cache_path(settings)
    if path is None:
        return
    try:
        cache = config.get_timing_cache()
        if cache is None:
            return
        os.makedirs(settings.cache_dir, exist_ok=True)
        blob = bytes(cache.serialize())
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "wb") as handle:
            handle.write(blob)
        os.replace(tmp, path)
    except Exception:
        log.debug("failed to persist TensorRT timing cache", exc_info=True)


def _network_is_strongly_typed(network: Any, trt: Any) -> bool:
    flag = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
    if flag is None:
        return False
    get_flag = getattr(network, "get_flag", None)
    if callable(get_flag):
        try:
            return bool(get_flag(flag))
        except Exception:
            pass
    return True


def _engine_bytes(network: Any, settings: Any, trt: Any) -> bytes:
    logger = _trt_logger()
    builder = trt.Builder(logger)

    config = builder.create_builder_config()
    if settings.workspace_bytes is not None:
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, int(settings.workspace_bytes)
        )

    if settings.optimization_level is not None and hasattr(
        config, "builder_optimization_level"
    ):
        config.builder_optimization_level = int(settings.optimization_level)

    # Strongly-typed TensorRT 10/11 networks reject weakly-typed FP16/BF16/INT8/FP8
    # BuilderFlags; precision is controlled purely by tensor dtypes and Q/DQ.
    if not _network_is_strongly_typed(network, trt):
        if settings.precision == "fp16":
            platform_fast = getattr(builder, "platform_has_fast_fp16", None)
            if platform_fast is not None and not platform_fast:
                log.warning("fp16 requested but the platform has no fast fp16 path")
            flag = getattr(trt.BuilderFlag, "FP16", None)
            if flag is not None:
                config.set_flag(flag)
        elif settings.precision in ("bf16", "int8", "fp8"):
            flag = getattr(trt.BuilderFlag, settings.precision.upper(), None)
            if flag is not None:
                config.set_flag(flag)

    if settings.tf32 is not None and hasattr(trt.BuilderFlag, "TF32"):
        tf32_flag = trt.BuilderFlag.TF32
        if settings.tf32:
            config.set_flag(tf32_flag)
        else:
            config.clear_flag(tf32_flag)

    if settings.refit and hasattr(trt.BuilderFlag, "REFIT"):
        config.set_flag(trt.BuilderFlag.REFIT)
    if getattr(settings, "direct_io", False) and hasattr(trt.BuilderFlag, "DIRECT_IO"):
        config.set_flag(trt.BuilderFlag.DIRECT_IO)
    if getattr(settings, "weight_streaming", False) and hasattr(
        trt.BuilderFlag, "WEIGHT_STREAMING"
    ):
        config.set_flag(trt.BuilderFlag.WEIGHT_STREAMING)
    if getattr(settings, "hardware_compatible", False) and hasattr(
        config, "hardware_compatibility_level"
    ):
        level = getattr(
            trt.HardwareCompatibilityLevel, "AMPERE_PLUS", None
        )
        if level is not None:
            config.hardware_compatibility_level = level

    if getattr(settings, "timing_cache", True):
        _load_timing_cache(config, settings)

    profile = builder.create_optimization_profile()
    dyn = settings.dynamic_shapes or {}
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        if tensor.name in dyn:
            lo, opt, hi = dyn[tensor.name]
            profile.set_shape(
                tensor.name,
                tuple(int(d) for d in lo),
                tuple(int(d) for d in opt),
                tuple(int(d) for d in hi),
            )
        else:
            shape = tuple(tensor.shape)
            profile.set_shape(tensor.name, shape, shape, shape)
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")

    if getattr(settings, "timing_cache", True):
        _save_timing_cache(config, settings)

    return bytes(serialized)


def _load_or_build(
    settings: Any, key: str, build: Callable[[], bytes]
) -> tuple[bytes, bool, float]:
    t0 = time.perf_counter()
    if settings.cache_dir is None:
        return build(), False, (time.perf_counter() - t0) * 1000.0
    os.makedirs(settings.cache_dir, exist_ok=True)
    path = os.path.join(settings.cache_dir, f"{key}.engine")
    if os.path.exists(path):
        log.debug("tensorrt engine cache hit: %s", path)
        with open(path, "rb") as handle:
            return handle.read(), True, (time.perf_counter() - t0) * 1000.0
    blob = build()
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as handle:
        handle.write(blob)
    os.replace(tmp, path)
    return blob, False, (time.perf_counter() - t0) * 1000.0


class EnginePlan:
    """A deserialized engine plus the metadata execution needs."""

    def __init__(
        self,
        engine: Any,
        input_names: list[str],
        output_names: list[str],
        io_dtypes: dict[str, Any],
        io_shapes: dict[str, tuple[int, ...]],
        precision: str = "fp32",
        engine_bytes: bytes | None = None,
        io_profiles: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] | None = None,
        cache_hit: bool = False,
        build_time_ms: float = 0.0,
        cache_key: str | None = None,
        active_input_indices: tuple[int, ...] | None = None,
        expected_total_args: int | None = None,
        frozen_weight_names: tuple[str, ...] = (),
        frozen_weight_dtypes: dict[str, str] | None = None,
    ) -> None:
        self.engine = engine
        self.input_names = input_names
        self.output_names = output_names
        self.io_dtypes = io_dtypes
        self.io_shapes = io_shapes
        self.precision = precision
        self.engine_bytes = engine_bytes
        self.io_profiles = io_profiles or {}
        self.cache_hit = cache_hit
        self.build_time_ms = build_time_ms
        self.cache_key = cache_key
        self.active_input_indices = active_input_indices
        self.expected_total_args = (
            expected_total_args if expected_total_args is not None else len(input_names)
        )
        self.frozen_weight_names = tuple(frozen_weight_names)
        self.frozen_weight_dtypes = dict(frozen_weight_dtypes or {})
        self.is_dynamic = any(-1 in shape for shape in io_shapes.values())

    def in_profile(self, input_name: str, shape: tuple[int, ...]) -> bool:
        """Check whether ``shape`` fits the compiled optimization profile."""

        bounds = self.io_profiles.get(input_name)
        if bounds is None:
            expected = self.io_shapes.get(input_name)
            return expected is None or expected == shape
        lo, _opt, hi = bounds
        if len(shape) != len(lo):
            return False
        return all(int(a) <= int(d) <= int(c) for a, d, c in zip(lo, shape, hi))

    def metadata(self) -> dict[str, Any]:
        return {
            "converters_abi": CONVERTERS_ABI,
            "input_names": list(self.input_names),
            "output_names": list(self.output_names),
            "io_dtypes": {k: _dtype_to_str(v) for k, v in self.io_dtypes.items()},
            "io_shapes": {k: list(v) for k, v in self.io_shapes.items()},
            "io_profiles": {
                k: [list(s) for s in v] for k, v in self.io_profiles.items()
            },
            "precision": self.precision,
            "is_dynamic": self.is_dynamic,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "build_time_ms": round(self.build_time_ms, 3),
            "engine_bytes": len(self.engine_bytes) if self.engine_bytes is not None else 0,
            "frozen_weight_names": list(self.frozen_weight_names),
            "frozen_weight_dtypes": dict(self.frozen_weight_dtypes),
            "active_input_indices": (
                list(self.active_input_indices)
                if self.active_input_indices is not None
                else None
            ),
            "expected_total_args": self.expected_total_args,
        }


def _deserialize_plan(
    blob: bytes,
    precision: str,
    cache_hit: bool = False,
    build_time_ms: float = 0.0,
    cache_key: str | None = None,
    active_input_indices: tuple[int, ...] | None = None,
    expected_total_args: int | None = None,
    frozen_weight_names: tuple[str, ...] = (),
    frozen_weight_dtypes: dict[str, str] | None = None,
) -> EnginePlan:
    trt = _trt()
    logger = _trt_logger()
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(blob)
    if engine is None:
        raise RuntimeError("TensorRT engine deserialization failed")

    dmap = _dtype_map(trt)
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    input_names = [
        name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
    ]
    output_names = [
        name
        for name in names
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
    ]
    io_dtypes = {
        name: dmap[engine.get_tensor_dtype(name)]
        for name in input_names + output_names
    }
    io_shapes = {
        name: tuple(engine.get_tensor_shape(name))
        for name in input_names + output_names
    }
    io_profiles: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {}
    if getattr(engine, "num_optimization_profiles", 0) > 0:
        for name in input_names:
            try:
                lo, opt, hi = engine.get_tensor_profile_shape(name, 0)
                io_profiles[name] = (tuple(lo), tuple(opt), tuple(hi))
            except Exception:
                pass
    return EnginePlan(
        engine=engine,
        input_names=input_names,
        output_names=output_names,
        io_dtypes=io_dtypes,
        io_shapes=io_shapes,
        precision=precision,
        engine_bytes=blob,
        io_profiles=io_profiles,
        cache_hit=cache_hit,
        build_time_ms=build_time_ms,
        cache_key=cache_key,
        active_input_indices=active_input_indices,
        expected_total_args=expected_total_args,
        frozen_weight_names=frozen_weight_names,
        frozen_weight_dtypes=frozen_weight_dtypes,
    )


def build_engine(
    graph_module: Any,
    example_inputs: list[Any],
    settings: Any,
) -> EnginePlan:
    """Translate the graph, build (or load), and deserialize the engine."""

    # Importing the impl package registers every converter.
    from ..conversion import impl  # noqa: F401

    trt = _trt()
    logger = _trt_logger()
    builder = trt.Builder(logger)
    network = _create_network(builder, trt)

    auto_scales: dict[str, float] | None = None
    channel_scales: dict[str, Any] | None = None
    col_absmax: dict[str, Any] | None = None
    if (
        getattr(settings, "calibrate", True)
        and settings.precision in ("int8", "fp8", "fp4")
        and _network_is_strongly_typed(network, trt)
        and example_inputs
    ):
        try:
            from ..calibration import calibrate_graph_full

            auto_scales, channel_scales, col_absmax = calibrate_graph_full(
                graph_module,
                [example_inputs],
                precision=settings.precision,
                percentile=float(getattr(settings, "calibration_percentile", 100.0)),
            )
        except Exception:
            log.debug("auto PTQ calibration skipped", exc_info=True)
            auto_scales = None
            channel_scales = None
            col_absmax = None

    interp = Interpreter(
        network,
        list(example_inputs),
        settings,
        trt,
        auto_scales=auto_scales,
        channel_scales=channel_scales,
        col_absmax=col_absmax,
    )
    interp.run(graph_module)

    key = _graph_key(
        graph_module,
        example_inputs,
        settings,
        auto_scales=auto_scales,
        frozen_indices=interp.frozen_indices,
    )
    blob, cache_hit, build_ms = _load_or_build(
        settings, key, lambda: _engine_bytes(network, settings, trt)
    )
    active_idx = tuple(interp.active_indices) if interp.frozen_indices else None
    return _deserialize_plan(
        blob=blob,
        precision=settings.precision,
        cache_hit=cache_hit,
        build_time_ms=build_ms,
        cache_key=key,
        active_input_indices=active_idx,
        expected_total_args=len(example_inputs),
        frozen_weight_names=tuple(interp.frozen_weight_names),
        frozen_weight_dtypes=dict(interp.frozen_weight_dtypes),
    )


def save_engine_artifact(plan: EnginePlan, path: str) -> tuple[str, str]:
    """Save a standalone ``.engine`` binary and ``.json`` metadata manifest."""

    if plan.engine_bytes is None:
        raise ValueError("EnginePlan has no serialized engine bytes to save")
    engine_path = path if path.endswith(".engine") else f"{path}.engine"
    meta_path = f"{engine_path}.json"
    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)
    with open(engine_path, "wb") as handle:
        handle.write(plan.engine_bytes)
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(plan.metadata(), handle, indent=2)
    return engine_path, meta_path


def load_engine_artifact(path: str) -> EnginePlan:
    """Load a standalone ``.engine`` + ``.json`` artifact without re-tracing."""

    engine_path = path if path.endswith(".engine") else f"{path}.engine"
    meta_path = f"{engine_path}.json"
    with open(engine_path, "rb") as handle:
        blob = handle.read()
    meta: dict[str, Any] = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
    raw_active = meta.get("active_input_indices")
    return _deserialize_plan(
        blob=blob,
        precision=str(meta.get("precision", "fp32")),
        cache_hit=True,
        build_time_ms=0.0,
        cache_key=meta.get("cache_key"),
        active_input_indices=tuple(raw_active) if raw_active is not None else None,
        expected_total_args=meta.get("expected_total_args"),
        frozen_weight_names=tuple(meta.get("frozen_weight_names") or ()),
        frozen_weight_dtypes=dict(meta.get("frozen_weight_dtypes") or {}),
    )
