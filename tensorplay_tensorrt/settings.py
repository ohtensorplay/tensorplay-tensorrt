"""Compilation settings for the TensorRT backend (v0.4.0).

Covers strongly-typed precisions (``fp32``, ``fp16``, ``bf16``, ``int8``,
``fp8``, Blackwell ``fp4`` NVFP4 block-16), declarative ``QuantSpec``,
offline weight constant folding (``freeze_weights``) with in-place ``refit``,
TRT <-> Stax hybrid co-compilation (``hybrid_mode``, ``stax_ops``),
optional C++20 fast-path runtime (``cpp_runtime``), dynamic optimization
profiles, PTQ calibration, SmoothQuant, persistent timing cache, and zero-copy
CUDA Graph replay.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping

from .quant_spec import QuantSpec

__all__ = [
    "CompilationSettings",
    "Settings",
    "SUPPORTED_PRECISIONS",
    "default_cache_dir",
]


def default_cache_dir() -> str:
    return os.environ.get(
        "TENSORPLAY_TENSORRT_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "tensorplay-tensorrt"),
    )


SUPPORTED_PRECISIONS = ("fp32", "fp16", "bf16", "int8", "fp8", "fp4")
SUPPORTED_HYBRID_MODES = ("trt_only", "trt_stax_llm")

_OPTION_KEYS = frozenset(
    {
        "precision",
        "quant_spec",
        "workspace_bytes",
        "cache_dir",
        "pass_through_build_failures",
        "dynamic_shapes",
        "quant_scales",
        "calibrate",
        "calibration_percentile",
        "smooth_quant",
        "smooth_quant_alpha",
        "freeze_weights",
        "tf32",
        "refit",
        "partition",
        "min_block_size",
        "fallback_backend",
        "hybrid_mode",
        "stax_ops",
        "cuda_graph",
        "cpp_runtime",
        "timing_cache",
        "optimization_level",
        "direct_io",
        "hardware_compatible",
        "weight_streaming",
        "fallback_out_of_range",
    }
)


@dataclass(frozen=True)
class CompilationSettings:
    """Immutable knobs for one engine build."""

    precision: str = "fp32"
    workspace_bytes: int | None = None
    cache_dir: str | None = field(default_factory=default_cache_dir)
    pass_through_build_failures: bool = False
    dynamic_shapes: Mapping[
        str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    ] | None = None
    quant_scales: Mapping[str, float] | None = None
    calibrate: bool = True
    calibration_percentile: float = 100.0
    smooth_quant: bool = False
    smooth_quant_alpha: float = 0.5
    #: Bake named weight placeholders (or ``nn.Parameter`` inputs when ``True``)
    #: as named TRT ``IConstantLayer`` nodes for offline FP4/FP8 constant folding
    #: and genuine in-place ``Runner.refit(weights)``.
    freeze_weights: bool | tuple[str, ...] = False
    tf32: bool | None = None
    refit: bool = False
    partition: bool = True
    min_block_size: int = 1
    fallback_backend: str = "eager"
    #: ``"trt_only"`` (default) or ``"trt_stax_llm"`` (delegates attention to Stax
    #: while TensorRT owns GEMM/MLP/Norm/RoPE subgraphs).
    hybrid_mode: str = "trt_only"
    #: Explicit op names routed to Stax/fallback even when TRT has a converter.
    stax_ops: tuple[str, ...] = ()
    cuda_graph: bool = False
    #: Use the compiled C++20 native TRT dispatch binding when available.
    cpp_runtime: bool = False
    timing_cache: bool = True
    optimization_level: int | None = None
    direct_io: bool = False
    hardware_compatible: bool = False
    weight_streaming: bool = False
    fallback_out_of_range: bool = True

    def __post_init__(self) -> None:
        if self.precision not in SUPPORTED_PRECISIONS:
            raise ValueError(
                f"unsupported tensorrt precision {self.precision!r}; "
                f"expected one of {SUPPORTED_PRECISIONS}"
            )
        if self.min_block_size < 1:
            raise ValueError(
                f"min_block_size must be >= 1, got {self.min_block_size!r}"
            )
        if self.fallback_backend not in ("eager", "stax"):
            raise ValueError(
                f"unsupported fallback_backend {self.fallback_backend!r}; "
                "expected 'eager' or 'stax'"
            )
        if self.hybrid_mode not in SUPPORTED_HYBRID_MODES:
            raise ValueError(
                f"unsupported hybrid_mode {self.hybrid_mode!r}; "
                f"expected one of {SUPPORTED_HYBRID_MODES}"
            )
        if isinstance(self.freeze_weights, list):
            object.__setattr__(self, "freeze_weights", tuple(str(x) for x in self.freeze_weights))
        elif isinstance(self.freeze_weights, tuple):
            object.__setattr__(self, "freeze_weights", tuple(str(x) for x in self.freeze_weights))
        elif not isinstance(self.freeze_weights, bool):
            raise ValueError(
                "freeze_weights must be a bool or sequence of placeholder names"
            )
        if isinstance(self.stax_ops, (list, set, frozenset)):
            object.__setattr__(self, "stax_ops", tuple(sorted(str(x) for x in self.stax_ops)))
        if self.optimization_level is not None and not (
            0 <= int(self.optimization_level) <= 5
        ):
            raise ValueError(
                f"optimization_level must be in [0, 5], got {self.optimization_level!r}"
            )
        if self.dynamic_shapes is not None:
            for name, bounds in self.dynamic_shapes.items():
                if not isinstance(bounds, (tuple, list)) or len(bounds) != 3:
                    raise ValueError(
                        f"dynamic_shapes[{name!r}] must be a (min, opt, max) 3-tuple"
                    )
                lo, opt, hi = (tuple(int(d) for d in s) for s in bounds)
                if not (len(lo) == len(opt) == len(hi)):
                    raise ValueError(
                        f"dynamic_shapes[{name!r}] rank mismatch: {lo}, {opt}, {hi}"
                    )
                if any(a <= 0 or a > b or b > c for a, b, c in zip(lo, opt, hi)):
                    raise ValueError(
                        f"dynamic_shapes[{name!r}] must satisfy 0 < min <= opt <= max: "
                        f"{lo}, {opt}, {hi}"
                    )
        if self.quant_scales is not None:
            for name, scale in self.quant_scales.items():
                if float(scale) <= 0.0:
                    raise ValueError(
                        f"quant_scales[{name!r}] must be > 0, got {scale!r}"
                    )
        if not (0.0 < float(self.calibration_percentile) <= 100.0):
            raise ValueError(
                f"calibration_percentile must be in (0, 100], "
                f"got {self.calibration_percentile!r}"
            )
        if not (0.0 <= float(self.smooth_quant_alpha) <= 1.0):
            raise ValueError(
                f"smooth_quant_alpha must be in [0, 1], "
                f"got {self.smooth_quant_alpha!r}"
            )

    def effective_stax_ops(self) -> frozenset[str]:
        ops = set(self.stax_ops)
        if self.hybrid_mode == "trt_stax_llm":
            ops.add("scaled_dot_product_attention")
        return frozenset(ops)

    def effective_fallback_backend(self) -> str:
        if self.hybrid_mode == "trt_stax_llm":
            return "stax"
        return self.fallback_backend

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, Any]) -> "CompilationSettings":
        known = _OPTION_KEYS | {"options"}
        unknown = (set(kwargs) - known) | (
            set(kwargs.get("options") or ()) - _OPTION_KEYS
        )
        if unknown:
            raise TypeError(
                f"tensorrt backend received unsupported option(s): {sorted(unknown)}"
            )
        options = dict(kwargs.get("options") or {})
        payload: dict[str, Any] = {}
        for name in _OPTION_KEYS:
            in_options = name in options
            in_kwargs = name in kwargs
            if in_options and in_kwargs:
                raise TypeError(f"tensorrt backend option {name!r} given twice")
            if in_options:
                payload[name] = options.pop(name)
            elif in_kwargs:
                payload[name] = kwargs[name]

        qspec = payload.pop("quant_spec", None)
        if qspec is not None:
            if not isinstance(qspec, QuantSpec):
                raise TypeError(f"quant_spec must be a QuantSpec, got {type(qspec)!r}")
            spec_opts = qspec.to_options()
            for k, v in spec_opts.items():
                payload.setdefault(k, v)

        return cls(**payload)


#: Historical spelling kept as an alias.
Settings = CompilationSettings
