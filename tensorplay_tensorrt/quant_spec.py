"""Declarative quantization specifications for TensorPlay TensorRT (v0.4.0).

Hardware-native declarative quantization specs covering FP16, BF16, INT8
(per-channel + SmoothQuant), FP8, and Blackwell NVFP4 (block-16 with offline
weight folding).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["QuantSpec"]


@dataclass(frozen=True)
class QuantSpec:
    """Declarative quantization policy lowered directly into TensorRT."""

    dtype: str = "fp8"
    weight_granularity: str = "per_channel"
    act_granularity: str = "per_tensor"
    block_size: int = 16
    calibrate: bool = True
    calibration_percentile: float = 100.0
    smooth_quant: bool = False
    smooth_quant_alpha: float = 0.5
    freeze_weights: bool | tuple[str, ...] = True

    def __post_init__(self) -> None:
        if self.dtype not in ("fp32", "fp16", "bf16", "int8", "fp8", "fp4"):
            raise ValueError(f"unsupported QuantSpec dtype {self.dtype!r}")
        if self.weight_granularity not in ("per_tensor", "per_channel", "block"):
            raise ValueError(
                f"unsupported weight_granularity {self.weight_granularity!r}"
            )
        if self.act_granularity not in ("per_tensor", "block"):
            raise ValueError(
                f"unsupported act_granularity {self.act_granularity!r}"
            )
        if self.block_size <= 0 or (self.block_size & (self.block_size - 1)) != 0:
            raise ValueError(
                f"block_size must be a positive power of two, got {self.block_size!r}"
            )

    @classmethod
    def nvfp4(
        cls,
        *,
        freeze_weights: bool | tuple[str, ...] = True,
        block_size: int = 16,
    ) -> "QuantSpec":
        """Blackwell NVFP4 block-16 preset with offline weight constant folding."""

        return cls(
            dtype="fp4",
            weight_granularity="block",
            act_granularity="block",
            block_size=block_size,
            calibrate=True,
            freeze_weights=freeze_weights,
        )

    @classmethod
    def fp8(
        cls,
        *,
        freeze_weights: bool | tuple[str, ...] = True,
        smooth_quant: bool = False,
        alpha: float = 0.5,
    ) -> "QuantSpec":
        """Ada/Hopper/Blackwell FP8 E4M3 per-channel preset."""

        return cls(
            dtype="fp8",
            weight_granularity="per_channel",
            act_granularity="per_tensor",
            calibrate=True,
            smooth_quant=smooth_quant,
            smooth_quant_alpha=alpha,
            freeze_weights=freeze_weights,
        )

    @classmethod
    def int8_smoothquant(
        cls,
        *,
        freeze_weights: bool | tuple[str, ...] = True,
        alpha: float = 0.5,
    ) -> "QuantSpec":
        """Ampere/Hopper/Blackwell INT8 per-channel + SmoothQuant preset."""

        return cls(
            dtype="int8",
            weight_granularity="per_channel",
            act_granularity="per_tensor",
            calibrate=True,
            smooth_quant=True,
            smooth_quant_alpha=alpha,
            freeze_weights=freeze_weights,
        )

    def to_options(self, **extra: Any) -> dict[str, Any]:
        """Convert this spec into a ``tp.compile(..., options=...)`` mapping."""

        opts: dict[str, Any] = {
            "precision": self.dtype,
            "calibrate": self.calibrate,
            "calibration_percentile": self.calibration_percentile,
            "smooth_quant": self.smooth_quant,
            "smooth_quant_alpha": self.smooth_quant_alpha,
            "freeze_weights": self.freeze_weights,
        }
        opts.update(extra)
        return opts
