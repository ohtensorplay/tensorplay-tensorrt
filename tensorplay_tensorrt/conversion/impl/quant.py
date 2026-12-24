"""Explicit quantization / dequantization (Q/DQ) converters.

Lowers ``quantize_per_tensor`` / ``dequantize_per_tensor`` /
``fake_quantize_per_tensor_affine`` to TensorRT's native
``IQuantizeLayer`` and ``IDequantizeLayer`` nodes for strongly-typed INT8/FP8
networks.
"""

from __future__ import annotations

from typing import Any

from .._converter_registry import register_converter
from .._conversion_context import ConversionContext
from ..converter_utils import UnsupportedOperand


def _scalar_f32_const(ctx: ConversionContext, value: float, name: str) -> Any:
    import numpy as np

    layer = ctx.net.add_constant(
        (), ctx.trt.Weights(np.array(float(value), dtype=np.float32))
    )
    layer.name = name
    return layer.get_output(0)


def _register(trt: Any) -> None:
    @register_converter("quantize_per_tensor")
    def convert_quantize_per_tensor(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        if len(args) < 4:
            raise ValueError("quantize_per_tensor expects input, scale, zero_point, dtype")
        inp, scale, zero_point = args[0], float(args[1]), int(args[2])
        if zero_point != 0:
            raise UnsupportedOperand(
                "TensorRT Q/DQ requires symmetric quantization (zero_point == 0)"
            )
        dtype_stem = str(args[3]).rsplit(".", 1)[-1].lower()
        if "int8" in dtype_stem:
            q_dtype = trt.DataType.INT8
        elif "fp8" in dtype_stem and hasattr(trt.DataType, "FP8"):
            q_dtype = trt.DataType.FP8
        else:
            raise UnsupportedOperand(f"unsupported quantize dtype {args[3]!r}")
        scale_t = _scalar_f32_const(ctx, scale, ctx.unique(f"{name}_scale"))
        layer = ctx.net.add_quantize(inp, scale_t, q_dtype)
        layer.name = name
        return layer.get_output(0)

    @register_converter("dequantize_per_tensor")
    def convert_dequantize_per_tensor(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        if len(args) < 2:
            raise ValueError("dequantize_per_tensor expects input and scale")
        inp, scale = args[0], float(args[1])
        out_dtype = trt.DataType.FLOAT
        if len(args) >= 4 and args[3] is not None:
            stem = str(args[3]).rsplit(".", 1)[-1].lower()
            if stem == "float16":
                out_dtype = trt.DataType.HALF
            elif stem == "bfloat16" and hasattr(trt.DataType, "BF16"):
                out_dtype = trt.DataType.BF16
        scale_t = _scalar_f32_const(ctx, scale, ctx.unique(f"{name}_scale"))
        layer = ctx.net.add_dequantize(inp, scale_t, out_dtype)
        layer.name = name
        return layer.get_output(0)

    @register_converter("fake_quantize_per_tensor_affine")
    def convert_fake_quant(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        if len(args) < 3:
            raise ValueError("fake_quantize_per_tensor_affine expects input, scale, zero_point")
        inp, scale, zero_point = args[0], float(args[1]), int(args[2])
        if zero_point != 0:
            raise UnsupportedOperand(
                "TensorRT Q/DQ requires symmetric quantization (zero_point == 0)"
            )
        scale_t = _scalar_f32_const(ctx, scale, ctx.unique(f"{name}_scale"))
        q_l = ctx.net.add_quantize(inp, scale_t, trt.DataType.INT8)
        q_l.name = ctx.unique(f"{name}_q")
        dq_l = ctx.net.add_dequantize(q_l.get_output(0), scale_t, inp.dtype)
        dq_l.name = name
        return dq_l.get_output(0)
