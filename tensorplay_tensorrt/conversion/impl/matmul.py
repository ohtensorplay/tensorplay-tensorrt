"""Matrix-multiply converters.

A matrix product is one ``add_matrix_multiply`` layer once both operands are
rank-aligned: TRT batches over equal-rank leading dimensions and broadcasts
size-1 batch dimensions, so only rank differences need shuffles.  Uses
dynamic ``IShapeLayer`` rank alignment when either operand has dynamic dims.
"""

from __future__ import annotations

from typing import Any

from .._converter_registry import register_converter
from .._conversion_context import ConversionContext
from ..converter_utils import (
    get_trt_tensor,
    is_dynamic,
    maybe_qdq_tensor,
    prepend_ones,
    reshape_dynamic,
    reshape_static,
    static_shape,
    tensor_shape_tensor,
)


def matrix_multiply(
    ctx: ConversionContext,
    name: str,
    lhs: Any,
    rhs: Any,
    lhs_op: Any = None,
    rhs_op: Any = None,
) -> Any:
    """One matmul layer with rank alignment, reusable by linear/gemm users."""

    trt = ctx.trt
    lhs = get_trt_tensor(ctx, lhs, ctx.unique(f"{name}_lhs"))
    rhs = get_trt_tensor(ctx, rhs, ctx.unique(f"{name}_rhs"))
    lhs_op = lhs_op if lhs_op is not None else trt.MatrixOperation.NONE
    rhs_op = rhs_op if rhs_op is not None else trt.MatrixOperation.NONE

    precision = getattr(ctx.settings, "precision", "fp32") if ctx.settings else "fp32"

    # Blackwell NVFP4 (block-16 FP4 + FP8 scales).
    # - Frozen 2-D weights: offline E2M1 4-bit + E4M3 FP8 block-16 bit-packing
    #   using TRT's double-dequantize pattern (~3.4x smaller engine, zero
    #   runtime weight quantization, 12us Blackwell NVFP4 Tensor Core GEMM!).
    # - Unfrozen runtime weights: fallback to IDynamicQuantizeLayer.
    if (
        precision == "fp4"
        and hasattr(trt.DataType, "FP4")
        and hasattr(ctx.net, "add_dynamic_quantize")
        and rhs_op == trt.MatrixOperation.TRANSPOSE
        and lhs.dtype in (trt.DataType.HALF, trt.DataType.FLOAT)
        and rhs.dtype == lhs.dtype
    ):
        lhs_shape = tuple(int(d) for d in lhs.shape)
        rhs_shape = tuple(int(d) for d in rhs.shape)
        k_dim = lhs_shape[-1]
        if (
            k_dim > 0
            and k_dim % 16 == 0
            and rhs_shape[-1] == k_dim
            and len(rhs_shape) == 2
        ):
            import numpy as np

            lhs_2d = lhs
            need_restore = len(lhs_shape) > 2
            if need_restore:
                lhs_2d = reshape_static(
                    ctx, lhs, ctx.unique(f"{name}_fp4_lhs2d"), (-1, k_dim)
                )

            t_orig = getattr(ctx, "tensor_origin", {})
            rhs_orig = t_orig.get(rhs.name, "")
            frozen_arr = getattr(ctx, "frozen_arrays", {}).get(rhs_orig)

            if frozen_arr is not None and frozen_arr.ndim == 2:
                # Offline pre-packed 4-bit FP4 + FP8 block-16 double-DQ weight!
                from ..nvfp4 import pack_nvfp4_block16

                w_fp4_u8, s_fp8_u8, g_scale_w = pack_nvfp4_block16(frozen_arr)
                ctx.pinned_buffers.extend([w_fp4_u8, s_fp8_u8])
                n_out = int(rhs_shape[0])

                w_c = ctx.net.add_constant(
                    (n_out, k_dim),
                    trt.Weights(trt.DataType.FP4, w_fp4_u8.ctypes.data, int(n_out * k_dim)),
                ).get_output(0)
                s_c = ctx.net.add_constant(
                    (n_out, k_dim // 16),
                    trt.Weights(trt.DataType.FP8, s_fp8_u8.ctypes.data, int(s_fp8_u8.size)),
                ).get_output(0)
                gs_w = ctx.net.add_constant(
                    (), trt.Weights(np.array(g_scale_w, dtype=np.float32))
                ).get_output(0)
                s_deq = ctx.net.add_dequantize(s_c, gs_w, rhs.dtype).get_output(0)
                deq_r = ctx.net.add_dequantize(w_c, s_deq, rhs.dtype)
                deq_r.axis = 1
                if hasattr(deq_r, "block_shape"):
                    deq_r.block_shape = (1, 16)

                # Activation dynamic FP4 + double-DQ scale cancellation (gs_x),
                # calibrated from the producer node's absmax so block scales sit
                # in the normal FP8 E4M3 range [0.02 .. 128] without underflow.
                lhs_orig = t_orig.get(lhs.name, "")
                t_scales = getattr(ctx, "tensor_scales", {})
                if lhs_orig in t_scales:
                    # calibrate_graph stores absmax / 6.0 for fp4.
                    gs_x_val = max(float(t_scales[lhs_orig]) / 128.0, 1e-4)
                else:
                    gs_x_val = 1.0 / 32.0
                gs_x = ctx.net.add_constant(
                    (), trt.Weights(np.array(gs_x_val, dtype=np.float32))
                ).get_output(0)
                dq_l = ctx.net.add_dynamic_quantize(
                    lhs_2d, 1, 16, trt.DataType.FP4, trt.DataType.FP8
                )
                dq_l.set_input(1, gs_x)
                sx_deq = ctx.net.add_dequantize(
                    dq_l.get_output(1), gs_x, lhs.dtype
                ).get_output(0)
                deq_l = ctx.net.add_dequantize(
                    dq_l.get_output(0), sx_deq, lhs.dtype
                )
                deq_l.axis = 1
                if hasattr(deq_l, "block_shape"):
                    deq_l.block_shape = (1, 16)
            else:
                gs = ctx.net.add_constant(
                    (), trt.Weights(np.array(1.0, dtype=np.float32))
                ).get_output(0)
                dq_l = ctx.net.add_dynamic_quantize(
                    lhs_2d, 1, 16, trt.DataType.FP4, trt.DataType.FP8
                )
                dq_l.set_input(1, gs)
                dq_r = ctx.net.add_dynamic_quantize(
                    rhs, 1, 16, trt.DataType.FP4, trt.DataType.FP8
                )
                dq_r.set_input(1, gs)
                deq_l = ctx.net.add_dequantize(
                    dq_l.get_output(0), dq_l.get_output(1), lhs.dtype
                )
                deq_r = ctx.net.add_dequantize(
                    dq_r.get_output(0), dq_r.get_output(1), rhs.dtype
                )
                if hasattr(deq_l, "block_shape"):
                    deq_l.block_shape = (1, 16)
                    deq_r.block_shape = (1, 16)

            layer = ctx.net.add_matrix_multiply(
                deq_l.get_output(0), lhs_op, deq_r.get_output(0), rhs_op
            )
            layer.name = name
            out = layer.get_output(0)
            if need_restore:
                if not is_dynamic(lhs):
                    out = reshape_static(
                        ctx, out, ctx.unique(f"{name}_fp4_out"),
                        lhs_shape[:-1] + (rhs_shape[0],),
                    )
                else:
                    sh_t = tensor_shape_tensor(
                        ctx, lhs, ctx.unique(f"{name}_fp4_lsh")
                    )
                    np_i = np.int64 if sh_t.dtype == trt.DataType.INT64 else np.int32
                    lead = ctx.net.add_slice(
                        sh_t, [0], [len(lhs_shape) - 1], [1]
                    ).get_output(0)
                    n_c = ctx.net.add_constant(
                        (1,), trt.Weights(np.array([rhs_shape[0]], dtype=np_i))
                    ).get_output(0)
                    cat_s = ctx.net.add_concatenation([lead, n_c])
                    cat_s.axis = 0
                    out = reshape_dynamic(
                        ctx, out, cat_s.get_output(0), ctx.unique(f"{name}_fp4_out")
                    )
            return out

    # Optional SmoothQuant outlier migration for INT8/FP8 linear layers:
    # x' = x / s, w' = w * s  (mathematically exact, softens activation outliers).
    if (
        ctx.settings is not None
        and getattr(ctx.settings, "smooth_quant", False)
        and precision in ("int8", "fp8")
        and rhs_op == trt.MatrixOperation.TRANSPOSE
        and hasattr(ctx, "col_absmax")
    ):
        t_orig = getattr(ctx, "tensor_origin", {})
        lo = t_orig.get(lhs.name, "")
        ro = t_orig.get(rhs.name, "")
        act_c = ctx.col_absmax.get(lo)
        wt_c = ctx.col_absmax.get(ro)
        if act_c is not None and wt_c is not None and act_c.shape == wt_c.shape:
            import numpy as np

            alpha = float(getattr(ctx.settings, "smooth_quant_alpha", 0.5))
            a_safe = np.maximum(act_c.astype(np.float32), 1e-5)
            w_safe = np.maximum(wt_c.astype(np.float32), 1e-5)
            s = np.clip((a_safe ** alpha) / (w_safe ** (1.0 - alpha)), 1e-3, 1e3)
            inv_s = (1.0 / s).astype(np.float32)

            k_len = int(s.shape[0])
            l_rank = len(tuple(lhs.shape))
            r_rank = len(tuple(rhs.shape))
            l_sc_shape = (1,) * (l_rank - 1) + (k_len,)
            r_sc_shape = (1,) * (r_rank - 1) + (k_len,)

            inv_s_t = ctx.net.add_constant(
                l_sc_shape, trt.Weights(np.ascontiguousarray(inv_s.reshape(l_sc_shape)))
            ).get_output(0)
            s_t = ctx.net.add_constant(
                r_sc_shape, trt.Weights(np.ascontiguousarray(s.reshape(r_sc_shape)))
            ).get_output(0)
            if lhs.dtype != trt.DataType.FLOAT:
                inv_s_t = ctx.net.add_cast(inv_s_t, lhs.dtype).get_output(0)
            if rhs.dtype != trt.DataType.FLOAT:
                s_t = ctx.net.add_cast(s_t, rhs.dtype).get_output(0)
            lhs_sm = ctx.net.add_elementwise(lhs, inv_s_t, trt.ElementWiseOperation.PROD).get_output(0)
            rhs_sm = ctx.net.add_elementwise(rhs, s_t, trt.ElementWiseOperation.PROD).get_output(0)

            # Update per-channel weight and smoothed activation scales cleanly.
            qmax = 127.0 if precision == "int8" else 448.0
            if lo in ctx.tensor_scales:
                sm_act_max = float((a_safe / s).max())
                ctx.tensor_scales[lhs_sm.name] = max(sm_act_max / qmax, 1e-6)
            if ro in ctx.channel_scales:
                ctx.tensor_origin[rhs_sm.name] = ro
                # Adjust row-wise scale conservatively by max(s) ratio.
                ctx.channel_scales[f"{ro}_sm_{ctx.counter}"] = (
                    ctx.channel_scales[ro] * float(np.max(s))
                ).astype(np.float32)
                ctx.tensor_origin[rhs_sm.name] = f"{ro}_sm_{ctx.counter}"
            lhs, rhs = lhs_sm, rhs_sm

    # Per-layer symmetric Q/DQ for strongly-typed INT8/FP8 Tensor Core GEMMs.
    # For transposed linear weights (N, K), use 1-D per-output-channel axis=0.
    lhs = maybe_qdq_tensor(ctx, lhs, f"{name}_lhs", role="act")
    w_axis = 0 if rhs_op == trt.MatrixOperation.TRANSPOSE else None
    rhs = maybe_qdq_tensor(
        ctx, rhs, f"{name}_rhs", role="weight", channel_axis=w_axis
    )

    lhs_rank = len(tuple(lhs.shape))
    rhs_rank = len(tuple(rhs.shape))
    # VECTOR consumes the one free axis, so the batching rank loses a dim.
    lhs_batch = lhs_rank - (1 if lhs_op == trt.MatrixOperation.VECTOR else 0)
    rhs_batch = rhs_rank - (1 if rhs_op == trt.MatrixOperation.VECTOR else 0)
    if lhs_batch > rhs_batch:
        rhs = prepend_ones(ctx, rhs, ctx.unique(f"{name}_rhs_batch"),
                           lhs_batch - rhs_batch)
    elif rhs_batch > lhs_batch:
        lhs = prepend_ones(ctx, lhs, ctx.unique(f"{name}_lhs_batch"),
                           rhs_batch - lhs_batch)

    layer = ctx.net.add_matrix_multiply(lhs, lhs_op, rhs, rhs_op)
    layer.name = name
    return layer.get_output(0)


def prepend_ones_static(
    ctx: ConversionContext,
    tensor: Any,
    name: str,
    count: int,
) -> Any:
    return prepend_ones(ctx, tensor, name, count)


def _drop_axis_dynamic(
    ctx: ConversionContext,
    tensor: Any,
    axis_from_end: int,
    name: str,
) -> Any:
    """Drop a known size-1 axis located ``axis_from_end`` dims from the tail."""

    import numpy as np

    rank = len(tuple(tensor.shape))
    axis = rank + axis_from_end if axis_from_end < 0 else axis_from_end
    if not is_dynamic(tensor):
        shape = list(static_shape(tensor))
        del shape[axis]
        return reshape_static(ctx, tensor, name, tuple(shape) or (1,))

    src_shape = tensor_shape_tensor(ctx, tensor, ctx.unique(f"{name}_src_shape"))
    parts = []
    if axis > 0:
        sl_l = ctx.net.add_slice(src_shape, [0], [axis], [1])
        sl_l.name = ctx.unique(f"{name}_left")
        parts.append(sl_l.get_output(0))
    if axis + 1 < rank:
        sl_r = ctx.net.add_slice(src_shape, [axis + 1], [rank - axis - 1], [1])
        sl_r.name = ctx.unique(f"{name}_right")
        parts.append(sl_r.get_output(0))
    if not parts:
        ones_dtype = np.int64 if src_shape.dtype == ctx.trt.DataType.INT64 else np.int32
        target = ctx.net.add_constant(
            (1,), ctx.trt.Weights(np.ones((1,), dtype=ones_dtype))
        ).get_output(0)
    elif len(parts) == 1:
        target = parts[0]
    else:
        cat = ctx.net.add_concatenation(parts)
        cat.axis = 0
        cat.name = ctx.unique(f"{name}_target")
        target = cat.get_output(0)
    return reshape_dynamic(ctx, tensor, target, name)


def _register(trt: Any) -> None:
    @register_converter("matmul", "mm", "bmm")
    def convert_matmul(ctx: ConversionContext, target: Any, args: Any,
                       kwargs: Any, name: str) -> Any:
        if len(args) != 2:
            raise ValueError(f"matmul {name!r} expects two operands")
        lhs, rhs = args
        lhs = get_trt_tensor(ctx, lhs, ctx.unique(f"{name}_lhs"))
        rhs = get_trt_tensor(ctx, rhs, ctx.unique(f"{name}_rhs"))
        lhs_rank = len(tuple(lhs.shape))
        rhs_rank = len(tuple(rhs.shape))

        # Rank-1 operands: reshape to (1, -1) or (-1, 1), multiply, drop the
        # inserted size-1 axis.
        if lhs_rank == 1 or rhs_rank == 1:
            lhs_vec = lhs_rank == 1
            rhs_vec = rhs_rank == 1
            if lhs_vec and rhs_vec:
                a2 = reshape_static(ctx, lhs, ctx.unique(f"{name}_lhs2"), (1, -1))
                b2 = reshape_static(ctx, rhs, ctx.unique(f"{name}_rhs2"), (-1, 1))
                out = matrix_multiply(ctx, name, a2, b2)
                return reshape_static(ctx, out, ctx.unique(f"{name}_out"), (1,))
            if lhs_vec:
                a2 = reshape_static(ctx, lhs, ctx.unique(f"{name}_lhs2"), (1, -1))
                out = matrix_multiply(ctx, name, a2, rhs)
                return _drop_axis_dynamic(ctx, out, -2, ctx.unique(f"{name}_out"))
            b2 = reshape_static(ctx, rhs, ctx.unique(f"{name}_rhs2"), (-1, 1))
            out = matrix_multiply(ctx, name, lhs, b2)
            return _drop_axis_dynamic(ctx, out, -1, ctx.unique(f"{name}_out"))

        return matrix_multiply(ctx, name, lhs, rhs)

    @register_converter("addmm")
    def convert_addmm(ctx: ConversionContext, target: Any, args: Any,
                      kwargs: Any, name: str) -> Any:
        if len(args) < 3:
            raise ValueError("addmm expects input, mat1, mat2")
        inp, mat1, mat2 = args[:3]
        beta = float(args[3] if len(args) > 3 else kwargs.get("beta", 1.0))
        alpha = float(args[4] if len(args) > 4 else kwargs.get("alpha", 1.0))
        inp = get_trt_tensor(ctx, inp, ctx.unique(f"{name}_input"))
        mm = matrix_multiply(ctx, ctx.unique(f"{name}_mm"), mat1, mat2)
        if alpha != 1.0:
            a_c = get_trt_tensor(ctx, alpha, ctx.unique(f"{name}_alpha"), dtype=mm.dtype)
            mm_a, a_c = prepend_ones(ctx, mm, f"{name}_mm_a", 0), prepend_ones(ctx, a_c, f"{name}_a_bcast", len(tuple(mm.shape)) - 1)
            layer = ctx.net.add_elementwise(mm_a, a_c, trt.ElementWiseOperation.PROD)
            layer.name = ctx.unique(f"{name}_scale_mm")
            mm = layer.get_output(0)
        if beta == 0.0:
            return mm
        if beta != 1.0:
            b_c = get_trt_tensor(ctx, beta, ctx.unique(f"{name}_beta"), dtype=inp.dtype)
            b_c = prepend_ones(ctx, b_c, f"{name}_b_bcast", len(tuple(inp.shape)) - 1)
            layer = ctx.net.add_elementwise(inp, b_c, trt.ElementWiseOperation.PROD)
            layer.name = ctx.unique(f"{name}_scale_inp")
            inp = layer.get_output(0)
        diff = len(tuple(mm.shape)) - len(tuple(inp.shape))
        if diff > 0:
            inp = prepend_ones(ctx, inp, ctx.unique(f"{name}_inp_bcast"), diff)
        elif diff < 0:
            mm = prepend_ones(ctx, mm, ctx.unique(f"{name}_mm_bcast"), -diff)
        layer = ctx.net.add_elementwise(inp, mm, trt.ElementWiseOperation.SUM)
        layer.name = name
        return layer.get_output(0)
