"""Compilation settings for the TensorRT backend.

The settings mirror what an engine build actually consumes: arithmetic
precision, workspace ceiling, and where serialized engines live.  Anything
the caller does not pin down is decided by the builder.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping

__all__ = ["CompilationSettings", "default_cache_dir"]


def default_cache_dir() -> str:
    return os.environ.get(
        "TENSORPLAY_TENSORRT_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "tensorplay-tensorrt"),
    )


SUPPORTED_PRECISIONS = ("fp32", "fp16", "bf16", "int8", "fp8")


@dataclass(frozen=True)
class CompilationSettings:
    """Immutable knobs for one engine build."""

    #: Arithmetic precision mode: ``"fp32"``, ``"fp16"``, ``"bf16"``, ``"int8"``, or ``"fp8"``.
    precision: str = "fp32"
    #: Workspace pool ceiling in bytes; ``None`` leaves the builder default.
    workspace_bytes: int | None = None
    #: Directory for serialized engines.  ``None`` disables the disk cache.
    cache_dir: str | None = field(default_factory=default_cache_dir)
    #: Raise on engine-build failure instead of running the region uncompiled.
    pass_through_build_failures: bool = False
    #: Optional per-input ``(min_shape, opt_shape, max_shape)`` optimization
    #: profiles enabling dynamic-shape TensorRT execution.
    dynamic_shapes: Mapping[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] | None = None

    def __post_init__(self) -> None:
        if self.precision not in SUPPORTED_PRECISIONS:
            raise ValueError(
                f"unsupported tensorrt precision {self.precision!r}; "
                f"expected one of {SUPPORTED_PRECISIONS}"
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

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, Any]) -> "CompilationSettings":
        """Build settings from ``compile(..., backend="tensorrt", options=...)``.

        Accepts either an ``options`` mapping or flat keyword spelling; the
        two spellings may not mix for the same key, and unknown keys are
        rejected so a typo never silently changes nothing.
        """

        options_keys = {
            "precision",
            "workspace_bytes",
            "cache_dir",
            "pass_through_build_failures",
            "dynamic_shapes",
        }
        known = options_keys | {"options"}
        unknown = (set(kwargs) - known) | (
            set(kwargs.get("options") or ()) - options_keys
        )
        if unknown:
            raise TypeError(
                f"tensorrt backend received unsupported option(s): {sorted(unknown)}"
            )
        options = dict(kwargs.get("options") or {})
        payload: dict[str, Any] = {}
        for name in options_keys:
            in_options = name in options
            in_kwargs = name in kwargs
            if in_options and in_kwargs:
                raise TypeError(f"tensorrt backend option {name!r} given twice")
            if in_options:
                payload[name] = options.pop(name)
            elif in_kwargs:
                payload[name] = kwargs[name]
        return cls(**payload)


#: Historical spelling kept as an alias.
Settings = CompilationSettings
