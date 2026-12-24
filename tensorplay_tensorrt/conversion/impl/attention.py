"""Attention, embedding, einsum, and stack converters.

Covers core modern Transformer / LLM operators on both static and dynamic
batch/sequence shapes:
- ``scaled_dot_product_attention`` (optional ``attn_mask``, ``is_causal`` via
  dynamic ``IFillLayer(LINSPACE)`` causal mask, custom ``scale``, ``enable_gqa``)
- ``embedding`` (handles both ``F.embedding(indices, weight)`` and
  ``tp.embedding(weight, indices)`` argument orders via ``IGatherLayer``)
- ``einsum`` (via ``IEinsumLayer``)
- ``stack`` (via unsqueeze + ``IConcatenationLayer``)
"""

from __future__ import annotations

import math
from typing import Any

from .._converter_registry import register_converter
from .._conversion_context import ConversionContext
from ..converter_utils import (
    broadcast,
    cast_tensor,
    get_trt_tensor,
    is_dynamic,
    prepend_ones,
    reshape_dynamic,
    reshape_static,
    shuffle_permute,
    tensor_shape_tensor,
    UnsupportedOperand,
)


def _repeat_kv_heads(
    ctx: ConversionContext,
    tensor: Any,
    repeats: int,
    name: str,
) -> Any:
    """Repeat KV head axis (dim -3) ``repeats`` times for GQA via gather."""

    import numpy as np

    shape = tuple(int(d) for d in tensor.shape)
    axis = len(shape) - 3
    kv_heads = shape[axis]
    if kv_heads < 0:
        raise UnsupportedOperand("enable_gqa requires static head count")
    indices = np.repeat(np.arange(kv_heads, dtype=np.int32), repeats)
    idx_layer = ctx.net.add_constant(
        (len(indices),), ctx.trt.Weights(indices)
    )
    idx_layer.name = ctx.unique(f"{name}_gqa_idx")
    g = ctx.net.add_gather(tensor, idx_layer.get_output(0), axis)
    g.name = name
    return g.get_output(0)


def _build_causal_mask(
    ctx: ConversionContext,
    q: Any,
    k: Any,
    scores_dtype: Any,
    name: str,
) -> Any:
    """Build a (1, ..., L_q, L_k) additive causal mask (0 kept, -inf masked).

    Uses ``IFillLayer(LINSPACE)`` fed from ``IShapeLayer`` so dynamic sequence
    lengths work without rebuilding the engine.
    """

    import numpy as np

    trt = ctx.trt
    q_rank = len(tuple(q.shape))
    q_shape = tensor_shape_tensor(ctx, q, ctx.unique(f"{name}_q_shape"))
    k_shape = tensor_shape_tensor(ctx, k, ctx.unique(f"{name}_k_shape"))

    q_len_t = ctx.net.add_slice(q_shape, [q_rank - 2], [1], [1]).get_output(0)
    k_len_t = ctx.net.add_slice(k_shape, [q_rank - 2], [1], [1]).get_output(0)

    q_fill = ctx.net.add_fill((1,), trt.FillOperation.LINSPACE, trt.DataType.INT32)
    q_fill.set_input(0, q_len_t)
    q_fill.alpha = 0
    q_fill.beta = 1
    q_fill.name = ctx.unique(f"{name}_q_idx")
    q_idx = q_fill.get_output(0)

    k_fill = ctx.net.add_fill((1,), trt.FillOperation.LINSPACE, trt.DataType.INT32)
    k_fill.set_input(0, k_len_t)
    k_fill.alpha = 0
    k_fill.beta = 1
    k_fill.name = ctx.unique(f"{name}_k_idx")
    k_idx = k_fill.get_output(0)

    # Reshape q_idx -> (L_q, 1) and k_idx -> (1, L_k)
    q_col = reshape_static(ctx, q_idx, ctx.unique(f"{name}_q_col"), (-1, 1))
    k_row = reshape_static(ctx, k_idx, ctx.unique(f"{name}_k_row"), (1, -1))

    # keep = q_idx >= k_idx  <=>  not (q_idx < k_idx)
    lt = ctx.net.add_elementwise(q_col, k_row, trt.ElementWiseOperation.LESS)
    lt.name = ctx.unique(f"{name}_lt")
    masked = lt.get_output(0)

    # Select -1e4 (fp16-safe) or -1e9 (fp32/bf16) where masked is True, else 0.
    neg_inf_val = -1e4 if scores_dtype == trt.DataType.HALF else -1e9
    neg_np = np.float16 if scores_dtype == trt.DataType.HALF else np.float32
    zero_t = ctx.net.add_constant(
        (1, 1), trt.Weights(np.array([[0.0]], dtype=neg_np))
    ).get_output(0)
    neg_t = ctx.net.add_constant(
        (1, 1), trt.Weights(np.array([[neg_inf_val]], dtype=neg_np))
    ).get_output(0)
    if scores_dtype not in (trt.DataType.FLOAT, trt.DataType.HALF):
        zero_t = ctx.net.add_cast(zero_t, scores_dtype).get_output(0)
        neg_t = ctx.net.add_cast(neg_t, scores_dtype).get_output(0)

    sel = ctx.net.add_select(masked, neg_t, zero_t)
    sel.name = ctx.unique(f"{name}_causal_bias")
    mask_2d = sel.get_output(0)
    return prepend_ones(ctx, mask_2d, ctx.unique(f"{name}_bcast"), q_rank - 2)


def _register(trt: Any) -> None:
    @register_converter("scaled_dot_product_attention")
    def convert_sdpa(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        if len(args) < 3:
            raise ValueError("scaled_dot_product_attention expects query, key, value")
        q, k, v = args[0], args[1], args[2]
        attn_mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
        is_causal = bool(args[5] if len(args) > 5 else kwargs.get("is_causal", False))
        scale = kwargs.get("scale")
        enable_gqa = bool(kwargs.get("enable_gqa", False))

        q_shape = tuple(int(d) for d in q.shape)
        k_shape = tuple(int(d) for d in k.shape)
        rank = len(q_shape)
        if rank < 3:
            raise UnsupportedOperand(
                f"scaled_dot_product_attention expects rank >= 3, got {q_shape}"
            )
        head_dim = q_shape[-1]
        if head_dim < 0:
            raise UnsupportedOperand(
                "scaled_dot_product_attention requires static head_dim"
            )

        if enable_gqa and rank >= 4:
            q_heads = q_shape[-3]
            k_heads = k_shape[-3]
            if q_heads > 0 and k_heads > 0 and k_heads != q_heads:
                if q_heads % k_heads != 0:
                    raise UnsupportedOperand(
                        f"GQA requires q_heads ({q_heads}) divisible by k_heads ({k_heads})"
                    )
                rep = q_heads // k_heads
                k = _repeat_kv_heads(ctx, k, rep, ctx.unique(f"{name}_k_gqa"))
                v = _repeat_kv_heads(ctx, v, rep, ctx.unique(f"{name}_v_gqa"))

        # Scores: (..., L_q, L_k) = Q @ K^T
        scores_l = ctx.net.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        )
        scores_l.name = ctx.unique(f"{name}_qk")
        scores = scores_l.get_output(0)

        scale_val = (1.0 / math.sqrt(float(head_dim))) if scale is None else float(scale)
        scale_t = get_trt_tensor(
            ctx, scale_val, ctx.unique(f"{name}_scale"), dtype=scores.dtype
        )
        scores_a, scale_b = broadcast(
            ctx, scores, scale_t, ctx.unique(f"{name}_s"), ctx.unique(f"{name}_sc")
        )
        mul_l = ctx.net.add_elementwise(scores_a, scale_b, trt.ElementWiseOperation.PROD)
        mul_l.name = ctx.unique(f"{name}_scaled")
        scores = mul_l.get_output(0)

        if is_causal:
            bias = _build_causal_mask(ctx, q, k, scores.dtype, name)
            scores, bias = broadcast(
                ctx, scores, bias, ctx.unique(f"{name}_sc2"), ctx.unique(f"{name}_cm")
            )
            add_l = ctx.net.add_elementwise(scores, bias, trt.ElementWiseOperation.SUM)
            add_l.name = ctx.unique(f"{name}_apply_causal")
            scores = add_l.get_output(0)

        if attn_mask is not None:
            mask_t = get_trt_tensor(ctx, attn_mask, ctx.unique(f"{name}_mask"))
            if mask_t.dtype == trt.DataType.BOOL:
                import numpy as np

                neg_inf_val = -1e4 if scores.dtype == trt.DataType.HALF else -1e9
                neg_np = np.float16 if scores.dtype == trt.DataType.HALF else np.float32
                zero_t = ctx.net.add_constant(
                    (1,), trt.Weights(np.array([0.0], dtype=neg_np))
                ).get_output(0)
                neg_t = ctx.net.add_constant(
                    (1,), trt.Weights(np.array([neg_inf_val], dtype=neg_np))
                ).get_output(0)
                if scores.dtype not in (trt.DataType.FLOAT, trt.DataType.HALF):
                    zero_t = ctx.net.add_cast(zero_t, scores.dtype).get_output(0)
                    neg_t = ctx.net.add_cast(neg_t, scores.dtype).get_output(0)
                mask_t, zero_t = broadcast(
                    ctx, mask_t, zero_t, ctx.unique(f"{name}_mb"), ctx.unique(f"{name}_mz")
                )
                mask_t, neg_t = broadcast(
                    ctx, mask_t, neg_t, ctx.unique(f"{name}_mb2"), ctx.unique(f"{name}_mn")
                )
                sel = ctx.net.add_select(mask_t, zero_t, neg_t)
                sel.name = ctx.unique(f"{name}_bool_mask")
                mask_t = sel.get_output(0)
            elif mask_t.dtype != scores.dtype:
                cast_l = ctx.net.add_cast(mask_t, scores.dtype)
                cast_l.name = ctx.unique(f"{name}_mask_cast")
                mask_t = cast_l.get_output(0)
            scores, mask_t = broadcast(
                ctx, scores, mask_t, ctx.unique(f"{name}_sm"), ctx.unique(f"{name}_mk")
            )
            add_l = ctx.net.add_elementwise(scores, mask_t, trt.ElementWiseOperation.SUM)
            add_l.name = ctx.unique(f"{name}_apply_mask")
            scores = add_l.get_output(0)

        sm = ctx.net.add_softmax(scores)
        sm.axes = 1 << (rank - 1)
        sm.name = ctx.unique(f"{name}_softmax")
        probs = sm.get_output(0)

        out_l = ctx.net.add_matrix_multiply(
            probs, trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        )
        out_l.name = name
        return out_l.get_output(0)

    @register_converter("embedding")
    def convert_embedding(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        if len(args) < 2:
            raise ValueError("embedding expects weight and indices")
        a0 = get_trt_tensor(ctx, args[0], ctx.unique(f"{name}_arg0"))
        a1 = get_trt_tensor(ctx, args[1], ctx.unique(f"{name}_arg1"))
        # F.embedding(indices, weight, ...) vs tp.embedding(weight, indices, ...)
        int_dtypes = (trt.DataType.INT32, trt.DataType.INT64)
        if a0.dtype in int_dtypes and a1.dtype not in int_dtypes:
            indices, weight = a0, a1
        else:
            weight, indices = a0, a1
        layer = ctx.net.add_gather(weight, indices, 0)
        layer.name = name
        return layer.get_output(0)

    @register_converter("einsum")
    def convert_einsum(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        if len(args) < 2:
            raise ValueError("einsum expects equation and at least one operand")
        equation = str(args[0])
        if len(args) == 2 and isinstance(args[1], (list, tuple)):
            raw_operands = list(args[1])
        else:
            raw_operands = list(args[1:])
        operands = [
            get_trt_tensor(ctx, op, ctx.unique(f"{name}_op{i}"))
            for i, op in enumerate(raw_operands)
        ]
        layer = ctx.net.add_einsum(operands, equation)
        layer.name = name
        return layer.get_output(0)

    @register_converter("stack")
    def convert_stack(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        if not args:
            raise ValueError("stack expects a tensor sequence")
        tensors = args[0]
        if not isinstance(tensors, (list, tuple)) or not tensors:
            raise ValueError("stack expects a non-empty tensor sequence")
        dim = int(args[1] if len(args) > 1 else kwargs.get("dim", 0))
        inputs = [
            get_trt_tensor(ctx, t, ctx.unique(f"{name}_in{i}"))
            for i, t in enumerate(tensors)
        ]
        rank = len(tuple(inputs[0].shape))
        if dim < 0:
            dim += rank + 1
        if not 0 <= dim <= rank:
            raise UnsupportedOperand(f"stack dim {dim} out of range for rank {rank}")

        expanded = []
        for i, t in enumerate(inputs):
            if not is_dynamic(t):
                sh = list(int(d) for d in t.shape)
                sh.insert(dim, 1)
                expanded.append(
                    reshape_static(ctx, t, ctx.unique(f"{name}_unsq{i}"), tuple(sh))
                )
            else:
                import numpy as np

                src_shape = tensor_shape_tensor(ctx, t, ctx.unique(f"{name}_sh{i}"))
                np_dt = np.int64 if src_shape.dtype == trt.DataType.INT64 else np.int32
                one = ctx.net.add_constant(
                    (1,), trt.Weights(np.ones((1,), dtype=np_dt))
                ).get_output(0)
                parts = []
                if dim > 0:
                    parts.append(
                        ctx.net.add_slice(src_shape, [0], [dim], [1]).get_output(0)
                    )
                parts.append(one)
                if dim < rank:
                    parts.append(
                        ctx.net.add_slice(
                            src_shape, [dim], [rank - dim], [1]
                        ).get_output(0)
                    )
                c = ctx.net.add_concatenation(parts)
                c.axis = 0
                expanded.append(
                    reshape_dynamic(ctx, t, c.get_output(0), ctx.unique(f"{name}_unsq{i}"))
                )

        cat = ctx.net.add_concatenation(expanded)
        cat.axis = dim
        cat.name = name
        return cat.get_output(0)

    @register_converter("rotary_embedding")
    def convert_rotary_embedding(
        ctx: ConversionContext,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str,
    ) -> Any:
        """Lower interleaved RoPE ``tp.rotary_embedding(x, cos, sin, position_offset=0)``.

        Supports static and dynamic batch/sequence lengths while keeping
        ``head_dim`` static (standard Transformer layout ``(..., S, D)``).
        """

        import numpy as np

        if len(args) < 3:
            raise ValueError("rotary_embedding expects input, cos, and sin")
        x = get_trt_tensor(ctx, args[0], ctx.unique(f"{name}_x"))
        cos = get_trt_tensor(ctx, args[1], ctx.unique(f"{name}_cos"))
        sin = get_trt_tensor(ctx, args[2], ctx.unique(f"{name}_sin"))
        pos_offset = int(
            args[3] if len(args) > 3 else kwargs.get("position_offset", 0)
        )

        x_shape = tuple(int(d) for d in x.shape)
        rank = len(x_shape)
        head_dim = x_shape[-1]
        if head_dim < 0 or head_dim % 2 != 0:
            raise UnsupportedOperand(
                f"rotary_embedding needs even static head_dim, got {head_dim}"
            )
        half = head_dim // 2

        # Extract even / odd interleaved components along the last axis.
        even_idx = ctx.net.add_constant(
            (half,), trt.Weights(np.arange(0, head_dim, 2, dtype=np.int32))
        ).get_output(0)
        odd_idx = ctx.net.add_constant(
            (half,), trt.Weights(np.arange(1, head_dim, 2, dtype=np.int32))
        ).get_output(0)
        x_even = ctx.net.add_gather(x, even_idx, rank - 1).get_output(0)
        x_odd = ctx.net.add_gather(x, odd_idx, rank - 1).get_output(0)

        # Slice cos/sin to [pos_offset : pos_offset + seq_len, :] using runtime seq_len.
        cos_shape = tuple(int(d) for d in cos.shape)
        cos_rank = len(cos_shape)
        if cos_rank == 2:
            x_sh_t = tensor_shape_tensor(ctx, x, ctx.unique(f"{name}_x_sh"))
            seq_len_t = ctx.net.add_slice(x_sh_t, [rank - 2], [1], [1]).get_output(0)
            np_i = np.int64 if seq_len_t.dtype == trt.DataType.INT64 else np.int32
            start_t = ctx.net.add_constant(
                (2,), trt.Weights(np.array([pos_offset, 0], dtype=np_i))
            ).get_output(0)
            half_t = ctx.net.add_constant(
                (1,), trt.Weights(np.array([half], dtype=np_i))
            ).get_output(0)
            sz_cat = ctx.net.add_concatenation([seq_len_t, half_t])
            sz_cat.axis = 0
            cos_sl = ctx.net.add_slice(cos, [0, 0], [1, half], [1, 1])
            cos_sl.set_input(1, start_t)
            cos_sl.set_input(2, sz_cat.get_output(0))
            cos = cos_sl.get_output(0)
            sin_sl = ctx.net.add_slice(sin, [0, 0], [1, half], [1, 1])
            sin_sl.set_input(1, start_t)
            sin_sl.set_input(2, sz_cat.get_output(0))
            sin = sin_sl.get_output(0)

        if cos.dtype != x.dtype:
            cos = ctx.net.add_cast(cos, x.dtype).get_output(0)
        if sin.dtype != x.dtype:
            sin = ctx.net.add_cast(sin, x.dtype).get_output(0)

        cos_b = prepend_ones(ctx, cos, ctx.unique(f"{name}_cos_b"), rank - len(tuple(cos.shape)))
        sin_b = prepend_ones(ctx, sin, ctx.unique(f"{name}_sin_b"), rank - len(tuple(sin.shape)))

        ew = trt.ElementWiseOperation
        t1 = ctx.net.add_elementwise(x_even, cos_b, ew.PROD).get_output(0)
        t2 = ctx.net.add_elementwise(x_odd, sin_b, ew.PROD).get_output(0)
        y_even = ctx.net.add_elementwise(t1, t2, ew.SUB).get_output(0)

        t3 = ctx.net.add_elementwise(x_even, sin_b, ew.PROD).get_output(0)
        t4 = ctx.net.add_elementwise(x_odd, cos_b, ew.PROD).get_output(0)
        y_odd = ctx.net.add_elementwise(t3, t4, ew.SUM).get_output(0)

        # Interleave (y_even, y_odd) back to (..., S, head_dim) via stack(-1) + reshape.
        def _append_one(t: Any, stem: str) -> Any:
            if not is_dynamic(t):
                return reshape_static(
                    ctx, t, ctx.unique(stem), tuple(int(d) for d in t.shape) + (1,)
                )
            sh = tensor_shape_tensor(ctx, t, ctx.unique(f"{stem}_sh"))
            np_i = np.int64 if sh.dtype == trt.DataType.INT64 else np.int32
            one = ctx.net.add_constant((1,), trt.Weights(np.ones((1,), dtype=np_i))).get_output(0)
            cc = ctx.net.add_concatenation([sh, one])
            cc.axis = 0
            return reshape_dynamic(ctx, t, cc.get_output(0), ctx.unique(stem))

        ye = _append_one(y_even, f"{name}_ye")
        yo = _append_one(y_odd, f"{name}_yo")
        st = ctx.net.add_concatenation([ye, yo])
        st.axis = rank
        stacked = st.get_output(0)
        if not is_dynamic(x):
            return reshape_static(ctx, stacked, name, x_shape)
        x_sh_final = tensor_shape_tensor(ctx, x, ctx.unique(f"{name}_out_sh"))
        return reshape_dynamic(ctx, stacked, x_sh_final, name)
