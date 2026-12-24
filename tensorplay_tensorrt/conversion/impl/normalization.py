"""Normalization converters.

Eval-mode batch norm folds into a per-channel scale and shift computed from
the running statistics; every operand stays a runtime tensor.  Layer norm and
RMS norm upcast variance/reduction math to FP32 when given FP16 inputs
to prevent FP16 overflow in deep Transformer blocks, and support dynamic
leading dimensions.  GroupNorm and InstanceNorm lower to TensorRT's native
fused ``add_normalization_v2`` kernel.
"""

from __future__ import annotations

from typing import Any

from .._converter_registry import register_converter
from .._conversion_context import ConversionContext
from ..converter_utils import (
    broadcast,
    get_trt_tensor,
    reshape_static,
    static_shape,
    UnsupportedOperand,
)


def _channel_aligned(
    ctx: ConversionContext,
    tensor: Any,
    name: str,
    input_rank: int,
) -> Any:
    shape = static_shape(tensor)
    if len(shape) != 1:
        raise UnsupportedOperand(
            f"batch-norm parameter must be 1-D, got shape {shape}"
        )
    aligned = (1, shape[0]) + (1,) * (input_rank - 2)
    return reshape_static(ctx, tensor, name, aligned)


def _fold_scale_shift(
    ctx: ConversionContext,
    name: str,
    input: Any,
    weight: Any,
    bias: Any,
    mean: Any,
    var: Any,
    eps: float,
) -> Any:
    trt = ctx.trt
    rank = len(tuple(input.shape))
    ew = lambda op, a, b, stem: _elementwise(ctx, op, a, b, ctx.unique(f"{name}_{stem}"))

    eps_t = get_trt_tensor(ctx, eps, ctx.unique(f"{name}_eps"), dtype=input.dtype)
    adjusted_var = ew(trt.ElementWiseOperation.SUM, var, eps_t, "adjusted_var")
    std = _unary(ctx, trt.UnaryOperation.SQRT, adjusted_var,
                 ctx.unique(f"{name}_std"))
    scale = ew(trt.ElementWiseOperation.DIV, weight, std, "scale")
    scaled_mean = ew(trt.ElementWiseOperation.PROD, mean, scale, "scaled_mean")
    shift = ew(trt.ElementWiseOperation.SUB, bias, scaled_mean, "shift")
    scale = _channel_aligned(ctx, scale, ctx.unique(f"{name}_scale_align"), rank)
    shift = _channel_aligned(ctx, shift, ctx.unique(f"{name}_shift_align"), rank)
    out = ew(trt.ElementWiseOperation.PROD, input, scale, "scaled")
    return ew(trt.ElementWiseOperation.SUM, out, shift, "shifted")


def _elementwise(ctx: ConversionContext, op: Any, a: Any, b: Any, name: str) -> Any:
    a, b = broadcast(ctx, a, b, name + "_a", name + "_b")
    layer = ctx.net.add_elementwise(a, b, op)
    layer.name = name
    return layer.get_output(0)


def _unary(ctx: ConversionContext, op: Any, tensor: Any, name: str) -> Any:
    layer = ctx.net.add_unary(tensor, op)
    layer.name = name
    return layer.get_output(0)


def _validate_normalized_shape(input: Any, normalized_shape: Any) -> tuple[int, ...]:
    if isinstance(normalized_shape, int):
        norm = (int(normalized_shape),)
    else:
        norm = tuple(int(dim) for dim in normalized_shape)
    in_shape = tuple(int(dim) for dim in input.shape)
    nd = len(norm)
    if nd == 0 or nd > len(in_shape):
        raise UnsupportedOperand(
            f"normalized_shape {norm} invalid for input shape {in_shape}"
        )
    for in_d, norm_d in zip(in_shape[len(in_shape) - nd :], norm):
        if in_d >= 0 and in_d != norm_d:
            raise UnsupportedOperand(
                "normalized_shape must match the trailing input dims"
            )
    return norm


def _fused_norm_v2(
    ctx: ConversionContext,
    trt: Any,
    name: str,
    x: Any,
    weight: Any,
    bias: Any,
    num_groups: int,
    eps: float,
) -> Any:
    import numpy as np

    rank = len(tuple(x.shape))
    if rank < 2:
        raise UnsupportedOperand(f"{name} requires rank >= 2, got {tuple(x.shape)}")
    channels = int(x.shape[1])
    if channels < 0:
        raise UnsupportedOperand(f"{name} requires static channel dimension")

    aligned = (1, channels) + (1,) * (rank - 2)
    if weight is None:
        w_t = ctx.net.add_constant(
            (channels,), ctx.trt.Weights(np.ones((channels,), dtype=np.float32))
        ).get_output(0)
        if x.dtype != trt.DataType.FLOAT:
            w_t = ctx.net.add_cast(w_t, x.dtype).get_output(0)
    else:
        w_t = get_trt_tensor(ctx, weight, ctx.unique(f"{name}_w"), dtype=x.dtype)
    if bias is None:
        b_t = ctx.net.add_constant(
            (channels,), ctx.trt.Weights(np.zeros((channels,), dtype=np.float32))
        ).get_output(0)
        if x.dtype != trt.DataType.FLOAT:
            b_t = ctx.net.add_cast(b_t, x.dtype).get_output(0)
    else:
        b_t = get_trt_tensor(ctx, bias, ctx.unique(f"{name}_b"), dtype=x.dtype)

    w_t = reshape_static(ctx, w_t, ctx.unique(f"{name}_w_align"), aligned)
    b_t = reshape_static(ctx, b_t, ctx.unique(f"{name}_b_align"), aligned)

    axes_mask = 0
    start_axis = 2 if int(num_groups) > 1 else 1
    for axis in range(start_axis, rank):
        axes_mask |= 1 << axis

    if hasattr(ctx.net, "add_normalization_v2"):
        layer = ctx.net.add_normalization_v2(x, w_t, b_t, axes_mask)
        layer.num_groups = int(num_groups)
        layer.epsilon = float(eps)
        layer.name = name
        return layer.get_output(0)

    # TRT < 10.15 add_normalization expects [1, num_groups, 1, ...] scale/bias;
    # run unit group norm then apply per-channel affine (w, b).
    g = int(num_groups)
    g_shape = (1, g) + (1,) * (rank - 2)
    ones_g = ctx.net.add_constant(
        g_shape, ctx.trt.Weights(np.ones(g_shape, dtype=np.float32))
    ).get_output(0)
    zeros_g = ctx.net.add_constant(
        g_shape, ctx.trt.Weights(np.zeros(g_shape, dtype=np.float32))
    ).get_output(0)
    if x.dtype != trt.DataType.FLOAT:
        ones_g = ctx.net.add_cast(ones_g, x.dtype).get_output(0)
        zeros_g = ctx.net.add_cast(zeros_g, x.dtype).get_output(0)
    layer = ctx.net.add_normalization(x, ones_g, zeros_g, axes_mask)
    layer.num_groups = g
    layer.epsilon = float(eps)
    layer.name = name
    out = layer.get_output(0)
    if weight is not None:
        out = _elementwise(ctx, trt.ElementWiseOperation.PROD, out, w_t, ctx.unique(f"{name}_affine_w"))
    if bias is not None:
        out = _elementwise(ctx, trt.ElementWiseOperation.SUM, out, b_t, ctx.unique(f"{name}_affine_b"))
    return out


def _register(trt: Any) -> None:
    @register_converter("batch_norm")
    def convert_batch_norm(ctx: ConversionContext, target: Any, args: Any,
                           kwargs: Any, name: str) -> Any:
        if len(args) < 8:
            raise ValueError("batch_norm expects input, weight, bias, mean, "
                             "var, training, momentum and eps")
        input, weight, bias, mean, var, training = args[:6]
        eps = float(args[7]) if len(args) > 7 else 1e-5
        if bool(training):
            raise UnsupportedOperand(
                "batch norm is lowered in eval mode only"
            )
        weight = get_trt_tensor(ctx, weight, ctx.unique(f"{name}_weight"),
                                dtype=input.dtype)
        bias = get_trt_tensor(ctx, bias, ctx.unique(f"{name}_bias"),
                              dtype=input.dtype)
        mean = get_trt_tensor(ctx, mean, ctx.unique(f"{name}_mean"),
                              dtype=input.dtype)
        var = get_trt_tensor(ctx, var, ctx.unique(f"{name}_var"),
                             dtype=input.dtype)
        return _fold_scale_shift(ctx, name, input, weight, bias, mean, var, eps)

    @register_converter("layer_norm")
    def convert_layer_norm(ctx: ConversionContext, target: Any, args: Any,
                           kwargs: Any, name: str) -> Any:
        if len(args) < 2:
            raise ValueError("layer_norm expects input and normalized_shape")
        orig_input, normalized_shape = args[0], args[1]
        weight = args[2] if len(args) > 2 else kwargs.get("weight")
        bias = args[3] if len(args) > 3 else kwargs.get("bias")
        eps = float(args[4] if len(args) > 4 else kwargs.get("eps", 1e-5))
        norm = _validate_normalized_shape(orig_input, normalized_shape)
        rank = len(tuple(orig_input.shape))
        nd = len(norm)
        axes = 0
        for offset in range(nd):
            axes |= 1 << (rank - 1 - offset)

        # Upcast FP16/BF16 variance accumulation to FP32 to prevent overflow.
        orig_dtype = orig_input.dtype
        upcast = orig_dtype == trt.DataType.HALF or (
            hasattr(trt.DataType, "BF16") and orig_dtype == trt.DataType.BF16
        )
        x = (
            ctx.net.add_cast(orig_input, trt.DataType.FLOAT).get_output(0)
            if upcast
            else orig_input
        )

        mean = ctx.net.add_reduce(x, trt.ReduceOperation.AVG, axes, True)
        mean.name = ctx.unique(f"{name}_mean")
        mean = mean.get_output(0)
        diff = _elementwise(ctx, trt.ElementWiseOperation.SUB, x, mean,
                            ctx.unique(f"{name}_center"))
        squared = _elementwise(ctx, trt.ElementWiseOperation.PROD, diff, diff,
                               ctx.unique(f"{name}_squared"))
        var = ctx.net.add_reduce(squared, trt.ReduceOperation.AVG, axes, True)
        var.name = ctx.unique(f"{name}_var")
        var = var.get_output(0)
        eps_t = get_trt_tensor(ctx, eps, ctx.unique(f"{name}_eps"), dtype=x.dtype)
        var = _elementwise(ctx, trt.ElementWiseOperation.SUM, var, eps_t,
                           ctx.unique(f"{name}_var_eps"))
        invstd = _unary(ctx, trt.UnaryOperation.SQRT, var,
                        ctx.unique(f"{name}_std"))
        invstd = _unary(ctx, trt.UnaryOperation.RECIP, invstd,
                        ctx.unique(f"{name}_invstd"))
        out = _elementwise(ctx, trt.ElementWiseOperation.PROD, diff, invstd,
                           ctx.unique(f"{name}_normalized"))
        if upcast:
            out = ctx.net.add_cast(out, orig_dtype).get_output(0)

        aligned = (1,) * (rank - nd) + norm
        if weight is not None:
            weight = get_trt_tensor(ctx, weight, ctx.unique(f"{name}_weight"),
                                    dtype=orig_dtype)
            weight = reshape_static(ctx, weight,
                                    ctx.unique(f"{name}_weight_align"), aligned)
            out = _elementwise(ctx, trt.ElementWiseOperation.PROD, out, weight,
                               ctx.unique(f"{name}_weighted"))
        if bias is not None:
            bias = get_trt_tensor(ctx, bias, ctx.unique(f"{name}_bias"),
                                  dtype=orig_dtype)
            bias = reshape_static(ctx, bias, ctx.unique(f"{name}_bias_align"),
                                  aligned)
            out = _elementwise(ctx, trt.ElementWiseOperation.SUM, out, bias,
                               ctx.unique(f"{name}_biased"))
        return out

    @register_converter("rms_norm")
    def convert_rms_norm(
        ctx: ConversionContext,
        target: Any,
        args: list[Any],
        kwargs: dict[str, Any],
        name: str,
    ) -> Any:
        """Lower ``F.rms_norm`` with FP32 variance accumulation for stability."""

        orig_x = args[0]
        normalized_shape = args[1] if len(args) > 1 else kwargs["normalized_shape"]
        norm = _validate_normalized_shape(orig_x, normalized_shape)
        weight = args[2] if len(args) > 2 else kwargs.get("weight", None)
        eps = args[3] if len(args) > 3 else kwargs.get("eps", None)
        eps_val = 1e-6 if eps is None else float(eps)

        rank = len(tuple(orig_x.shape))
        nd = len(norm)
        axes_mask = 0
        for axis in range(rank - nd, rank):
            axes_mask |= 1 << axis

        orig_dtype = orig_x.dtype
        upcast = orig_dtype == trt.DataType.HALF or (
            hasattr(trt.DataType, "BF16") and orig_dtype == trt.DataType.BF16
        )
        x = (
            ctx.net.add_cast(orig_x, trt.DataType.FLOAT).get_output(0)
            if upcast
            else orig_x
        )

        sq = _elementwise(ctx, trt.ElementWiseOperation.PROD, x, x, ctx.unique(f"{name}_sq"))
        mean_sq = ctx.net.add_reduce(sq, trt.ReduceOperation.AVG, axes_mask, keep_dims=True)
        mean_sq.name = ctx.unique(f"{name}_mean_sq")
        eps_c = get_trt_tensor(ctx, eps_val, ctx.unique(f"{name}_eps"), dtype=x.dtype)
        var = _elementwise(
            ctx, trt.ElementWiseOperation.SUM, mean_sq.get_output(0), eps_c, ctx.unique(f"{name}_eps_add")
        )
        rms = _unary(ctx, trt.UnaryOperation.SQRT, var, ctx.unique(f"{name}_rms"))
        inv_rms = _unary(ctx, trt.UnaryOperation.RECIP, rms, ctx.unique(f"{name}_inv_rms"))
        out = _elementwise(ctx, trt.ElementWiseOperation.PROD, x, inv_rms, ctx.unique(f"{name}_norm"))
        if upcast:
            out = ctx.net.add_cast(out, orig_dtype).get_output(0)

        if weight is not None:
            w = get_trt_tensor(ctx, weight, ctx.unique(f"{name}_weight"), dtype=orig_dtype)
            aligned = (1,) * (rank - nd) + norm
            w = reshape_static(ctx, w, ctx.unique(f"{name}_weight_align"), aligned)
            out = _elementwise(ctx, trt.ElementWiseOperation.PROD, out, w, ctx.unique(f"{name}_weighted"))
        return out

    @register_converter("group_norm")
    def convert_group_norm(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        if len(args) < 2:
            raise ValueError("group_norm expects input and num_groups")
        x, num_groups = args[0], int(args[1])
        weight = args[2] if len(args) > 2 else kwargs.get("weight")
        bias = args[3] if len(args) > 3 else kwargs.get("bias")
        eps = float(args[4] if len(args) > 4 else kwargs.get("eps", 1e-5))
        return _fused_norm_v2(ctx, trt, name, x, weight, bias, num_groups, eps)

    @register_converter("instance_norm")
    def convert_instance_norm(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        x = args[0]
        channels = int(x.shape[1])
        weight = args[3] if len(args) > 3 else kwargs.get("weight")
        bias = args[4] if len(args) > 4 else kwargs.get("bias")
        eps = float(args[7] if len(args) > 7 else kwargs.get("eps", 1e-5))
        return _fused_norm_v2(ctx, trt, name, x, weight, bias, channels, eps)
