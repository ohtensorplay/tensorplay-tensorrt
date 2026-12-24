"""Shape-changing converters.

Reshape-style changes go through a shuffle layer's reshape input, which also
supports ``-1`` inference and ``0`` copy semantics.  Dynamic-shape tensors use
``IShapeLayer`` compositions for ``flatten``, ``squeeze``, ``unsqueeze``,
``zeros_like``, and ``ones_like``.
"""

from __future__ import annotations

from typing import Any

from .._converter_registry import register_converter
from .._conversion_context import ConversionContext
from ..converter_utils import (
    cast_tensor,
    is_dynamic,
    reshape_dynamic,
    reshape_static,
    static_shape,
    tensor_shape_tensor,
    UnsupportedOperand,
)


def _reshape_from_args(ctx: ConversionContext, name: str, input: Any,
                       rest: Any) -> Any:
    """Collect shape arguments: one sequence or scalars spread over args."""

    if len(rest) == 1 and isinstance(rest[0], (list, tuple)):
        dims = tuple(int(dim) for dim in rest[0])
    else:
        dims = tuple(int(dim) for dim in rest)
    if not dims:
        raise UnsupportedOperand(f"{name!r} received an empty target shape")
    return reshape_static(ctx, input, name, dims)


def _flatten_shape(shape: tuple[int, ...], start: int, end: int) -> tuple[int, ...]:
    rank = len(shape)
    if start < 0:
        start += rank
    if end < 0:
        end += rank
    if not 0 <= start < rank or not 0 <= end < rank or end < start:
        raise UnsupportedOperand(
            f"flatten range [{start}, {end}] invalid for rank {rank}"
        )
    collapsed = 1
    for dim in shape[start:end + 1]:
        collapsed *= dim
    return shape[:start] + (collapsed,) + shape[end + 1:]


def _const_i64_or_match(ctx: ConversionContext, values: list[int], ref_shape: Any, name: str) -> Any:
    import numpy as np

    np_dtype = np.int64 if ref_shape.dtype == ctx.trt.DataType.INT64 else np.int32
    arr = np.array(values, dtype=np_dtype)
    layer = ctx.net.add_constant((len(values),), ctx.trt.Weights(arr))
    layer.name = name
    return layer.get_output(0)


def _register(trt: Any) -> None:
    @register_converter("view", "reshape")
    def convert_view(ctx: ConversionContext, target: Any, args: Any,
                     kwargs: Any, name: str) -> Any:
        if len(args) < 2:
            raise ValueError(f"{name!r} expects input and target shape")
        return _reshape_from_args(ctx, name, args[0], args[1:])

    @register_converter("flatten")
    def convert_flatten(ctx: ConversionContext, target: Any, args: Any,
                        kwargs: Any, name: str) -> Any:
        if not args:
            raise ValueError("flatten expects an input")
        input = args[0]
        start = int(args[1] if len(args) > 1 else kwargs.get("start_dim", 0))
        end = int(args[2] if len(args) > 2 else kwargs.get("end_dim", -1))
        if not is_dynamic(input):
            return reshape_static(
                ctx, input, name, _flatten_shape(static_shape(input), start, end)
            )
        # Dynamic flatten: copy non-flattened dims with 0 and infer the
        # collapsed dimension with -1 (valid for any single dynamic range).
        rank = len(tuple(input.shape))
        if start < 0:
            start += rank
        if end < 0:
            end += rank
        if not 0 <= start < rank or not 0 <= end < rank or end < start:
            raise UnsupportedOperand(
                f"flatten range [{start}, {end}] invalid for rank {rank}"
            )
        target_dims = (0,) * start + (-1,) + (0,) * (rank - end - 1)
        return reshape_static(ctx, input, name, target_dims)

    @register_converter("squeeze")
    def convert_squeeze(ctx: ConversionContext, target: Any, args: Any,
                        kwargs: Any, name: str) -> Any:
        if not args:
            raise ValueError("squeeze expects an input")
        input = args[0]
        raw_shape = tuple(int(dim) for dim in input.shape)
        rank = len(raw_shape)
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        if dim is None:
            if is_dynamic(input):
                raise UnsupportedOperand("squeeze() without dim needs static shapes")
            drop = tuple(index for index, size in enumerate(raw_shape) if size == 1)
        else:
            d = int(dim)
            if d < 0:
                d += rank
            drop = (d,)
        if not drop:
            return input
        if not is_dynamic(input):
            kept = [size for index, size in enumerate(raw_shape) if index not in drop] or [1]
            return reshape_static(ctx, input, name, tuple(kept))

        src_shape = tensor_shape_tensor(ctx, input, ctx.unique(f"{name}_src_shape"))
        kept_indices = [i for i in range(rank) if i not in drop]
        if not kept_indices:
            target_t = _const_i64_or_match(ctx, [1], src_shape, ctx.unique(f"{name}_one"))
            return reshape_dynamic(ctx, input, target_t, name)
        idx_t = _const_i64_or_match(ctx, kept_indices, src_shape, ctx.unique(f"{name}_idx"))
        g = ctx.net.add_gather(src_shape, idx_t, 0)
        g.name = ctx.unique(f"{name}_kept_shape")
        return reshape_dynamic(ctx, input, g.get_output(0), name)

    @register_converter("unsqueeze")
    def convert_unsqueeze(ctx: ConversionContext, target: Any, args: Any,
                          kwargs: Any, name: str) -> Any:
        if len(args) < 2:
            raise ValueError("unsqueeze expects input and dim")
        input = args[0]
        raw_shape = list(int(d) for d in input.shape)
        dim = int(args[1])
        if dim < 0:
            dim += len(raw_shape) + 1
        if not 0 <= dim <= len(raw_shape):
            raise UnsupportedOperand(f"unsqueeze dim {args[1]} out of range")
        if not is_dynamic(input):
            raw_shape.insert(dim, 1)
            return reshape_static(ctx, input, name, tuple(raw_shape))

        rank = len(raw_shape)
        src_shape = tensor_shape_tensor(ctx, input, ctx.unique(f"{name}_src_shape"))
        one = _const_i64_or_match(ctx, [1], src_shape, ctx.unique(f"{name}_one"))
        parts = []
        if dim > 0:
            sl_l = ctx.net.add_slice(src_shape, [0], [dim], [1])
            sl_l.name = ctx.unique(f"{name}_left")
            parts.append(sl_l.get_output(0))
        parts.append(one)
        if dim < rank:
            sl_r = ctx.net.add_slice(src_shape, [dim], [rank - dim], [1])
            sl_r.name = ctx.unique(f"{name}_right")
            parts.append(sl_r.get_output(0))
        cat = ctx.net.add_concatenation(parts)
        cat.axis = 0
        cat.name = ctx.unique(f"{name}_target_shape")
        return reshape_dynamic(ctx, input, cat.get_output(0), name)

    @register_converter("expand")
    def convert_expand(ctx: ConversionContext, target: Any, args: Any,
                       kwargs: Any, name: str) -> Any:
        if len(args) < 2:
            raise ValueError("expand expects input and target sizes")
        input = args[0]
        rest = args[1:]
        if len(rest) == 1 and isinstance(rest[0], (list, tuple)):
            sizes = list(int(size) for size in rest[0])
        else:
            sizes = list(int(size) for size in rest)
        shape = list(static_shape(input))
        rank = len(sizes)
        if rank < len(shape):
            sizes = list(shape[: len(shape) - rank]) + sizes
            rank = len(sizes)
        offset = rank - len(shape)
        for index, size in enumerate(sizes):
            existing = shape[index - offset] if index >= offset else None
            if size == -1:
                sizes[index] = existing if existing is not None else 1
            elif existing is None:
                if size < 1:
                    raise UnsupportedOperand(
                        f"cannot expand a new leading dim to {size}"
                    )
            elif size != existing and existing != 1:
                raise UnsupportedOperand(
                    f"cannot expand dim {index} from {existing} to {size}"
                )
        rank = len(sizes)
        if len(shape) < rank:
            input = reshape_static(
                ctx, input, ctx.unique(f"{name}_align"),
                (1,) * (rank - len(shape)) + tuple(shape),
            )
        aligned = list(static_shape(input))
        strides = [0 if aligned[index] == 1 else 1 for index in range(rank)]
        layer = ctx.net.add_slice(input, [0] * rank, sizes, strides)
        layer.name = name
        return layer.get_output(0)

    @register_converter("contiguous", "clone", "detach", "dropout")
    def convert_identity(ctx: ConversionContext, target: Any, args: Any,
                         kwargs: Any, name: str) -> Any:
        if not args:
            raise ValueError(f"{name!r} expects an input")
        layer = ctx.net.add_shuffle(args[0])
        layer.name = name
        return layer.get_output(0)

    @register_converter("zeros_like", "ones_like")
    def convert_like_fill(ctx: ConversionContext, target: Any, args: Any,
                          kwargs: Any, name: str) -> Any:
        if not args:
            raise ValueError(f"{name!r} expects an input")
        import numpy as np

        src = args[0]
        value = 0.0 if name == "zeros_like" else 1.0
        target_dtype = src.dtype
        if not is_dynamic(src):
            shape = static_shape(src)
            needs_bf16 = (
                hasattr(trt.DataType, "BF16") and target_dtype == trt.DataType.BF16
            )
            np_dtype = np.float32 if needs_bf16 else {
                trt.DataType.FLOAT: np.float32,
                trt.DataType.HALF: np.float16,
                trt.DataType.INT32: np.int32,
                trt.DataType.INT64: np.int64,
                trt.DataType.BOOL: np.bool_,
            }.get(target_dtype, np.float32)
            weights = ctx.trt.Weights(np.full(shape, value, dtype=np_dtype))
            layer = ctx.net.add_constant(shape, weights)
            layer.name = name
            out = layer.get_output(0)
            if needs_bf16:
                out = cast_tensor(ctx, out, ctx.unique(f"{name}_bf16"), "bfloat16")
            return out

        # Dynamic shape: broadcast a scalar constant via stride-0 slice.
        rank = len(tuple(src.shape))
        scalar = ctx.net.add_constant(
            (1,) * rank, ctx.trt.Weights(np.full((1,) * rank, value, dtype=np.float32))
        ).get_output(0)
        if target_dtype != trt.DataType.FLOAT:
            cast_l = ctx.net.add_cast(scalar, target_dtype)
            cast_l.name = ctx.unique(f"{name}_cast")
            scalar = cast_l.get_output(0)
        out_shape = tensor_shape_tensor(ctx, src, ctx.unique(f"{name}_shape"))
        sl = ctx.net.add_slice(scalar, [0] * rank, [1] * rank, [0] * rank)
        sl.set_input(2, out_shape)
        sl.name = name
        return sl.get_output(0)
