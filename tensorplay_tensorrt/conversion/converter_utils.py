"""Shared helpers for operation converters.

Every converter receives already-interpreted operands, but an operand may be
an ITensor (a value a producer layer emitted) or a literal that rode through
the frontend (a Python number).  :func:`get_trt_tensor` is the one door every
converter uses to turn either into an ITensor, and :func:`broadcast` is how
binary converters rank-align their operands before adding the layer.

Dynamic-shape helpers (``is_dynamic``, ``tensor_shape_tensor``,
``reshape_dynamic``, ``prepend_ones``) use ``IShapeLayer`` when a tensor has
unknown dimensions (``-1``) so networks build and run across dynamic profiles.
"""

from __future__ import annotations

from typing import Any

from ._conversion_context import ConversionContext

__all__ = [
    "UnsupportedOperand",
    "add_qdq",
    "maybe_qdq_tensor",
    "axes_mask",
    "broadcast",
    "cast_tensor",
    "create_constant",
    "get_trt_tensor",
    "is_dynamic",
    "positive_dims",
    "prepend_ones",
    "reshape_dynamic",
    "reshape_static",
    "shuffle_permute",
    "static_shape",
    "squeeze_dims",
    "tensor_shape_tensor",
    "trt_dtype",
]


class UnsupportedOperand(Exception):
    """An operand the converter layer cannot freeze or pass through."""


# TensorPlay dtype name -> TensorRT DataType member name.  float64 has no
# TensorRT equivalent and folds into float32.
_DTYPE_NAME_TO_TRT = {
    "bfloat16": "BF16",
    "BF16": "BF16",
    "float16": "HALF",
    "HALF": "HALF",
    "float32": "FLOAT",
    "FLOAT": "FLOAT",
    "float64": "FLOAT",
    "int8": "INT8",
    "INT8": "INT8",
    "uint8": "UINT8",
    "UINT8": "UINT8",
    "int32": "INT32",
    "INT32": "INT32",
    "int64": "INT64",
    "INT64": "INT64",
    "bool": "BOOL",
    "BOOL": "BOOL",
}

_NUMPY_DTYPES = {
    "bool": "bool_",
    "BOOL": "bool_",
    "int8": "int8",
    "INT8": "int8",
    "uint8": "uint8",
    "UINT8": "uint8",
    "int32": "int32",
    "INT32": "int32",
    "int64": "int64",
    "INT64": "int64",
    "float16": "float16",
    "HALF": "float16",
    "float32": "float32",
    "FLOAT": "float32",
}


def _dtype_name(dtype: Any) -> str:
    return str(dtype).rsplit(".", 1)[-1]


def is_dynamic(tensor: Any) -> bool:
    """True when ``tensor`` has any build-time-unknown dimension (``-1``)."""

    return any(int(d) < 0 for d in tuple(tensor.shape))


def trt_dtype(trt: Any, dtype: Any) -> Any:
    """TensorPlay ``DType`` to the matching ``trt.DataType`` member."""

    trt_name = _DTYPE_NAME_TO_TRT.get(_dtype_name(dtype))
    if trt_name is None:
        raise ValueError(f"unsupported dtype for TensorRT: {dtype}")
    return getattr(trt.DataType, trt_name)


def create_constant(
    ctx: ConversionContext,
    value: Any,
    name: str,
    dtype: Any = None,
) -> Any:
    """Freeze ``value`` as a constant layer producing one ITensor.

    Scalars become shape-``(1,)`` constants -- elementwise layers broadcast a
    size-1 trailing dimension against the sibling operand.  ``dtype`` pins
    the element type; ``bfloat16`` constants are materialized as ``float32``
    and cast to ``BF16`` because NumPy has no native bfloat16 dtype.
    """

    import numpy as np

    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        target_name = _dtype_name(dtype) if dtype is not None else None
        needs_bf16_cast = target_name in ("bfloat16", "BF16") and hasattr(
            ctx.trt.DataType, "BF16"
        )
        if dtype is not None and not needs_bf16_cast:
            np_name = _NUMPY_DTYPES.get(target_name)
            if np_name is not None:
                arr = np.ascontiguousarray(arr.astype(getattr(np, np_name)))
        weights = ctx.trt.Weights(arr)
        layer = ctx.net.add_constant(tuple(arr.shape), weights)
        layer.name = name
        out = layer.get_output(0)
        if needs_bf16_cast:
            cast_layer = ctx.net.add_cast(out, ctx.trt.DataType.BF16)
            cast_layer.name = ctx.unique(f"{name}_bf16")
            out = cast_layer.get_output(0)
        return out

    target_name = _dtype_name(dtype) if dtype is not None else None
    needs_bf16_cast = target_name in ("bfloat16", "BF16") and hasattr(
        ctx.trt.DataType, "BF16"
    )

    if needs_bf16_cast:
        np_dtype = np.float32
    elif dtype is not None:
        np_name = _NUMPY_DTYPES.get(target_name)
        np_dtype = getattr(np, np_name) if np_name is not None else np.float32
    elif isinstance(value, bool):
        np_dtype = np.bool_
    elif isinstance(value, int):
        np_dtype = np.int64
    else:
        np_dtype = np.float32

    if isinstance(value, (list, tuple)):
        array = np.array(value, dtype=np_dtype)
        weights = ctx.trt.Weights(array)
        layer = ctx.net.add_constant(tuple(array.shape), weights)
    else:
        weights = ctx.trt.Weights(np.array([value], dtype=np_dtype))
        layer = ctx.net.add_constant((1,), weights)
    layer.name = name
    out = layer.get_output(0)
    if needs_bf16_cast:
        cast_layer = ctx.net.add_cast(out, ctx.trt.DataType.BF16)
        cast_layer.name = ctx.unique(f"{name}_bf16")
        out = cast_layer.get_output(0)
    return out


def get_trt_tensor(
    ctx: ConversionContext,
    value: Any,
    name: str,
    dtype: Any = None,
) -> Any:
    """Coerce one operand into an ITensor.

    An ITensor passes through; anything else (a Python number, an array) is
    frozen as a constant layer.  ``dtype`` comes from the sibling tensor
    operand when the call site has one.
    """

    import numpy as np

    if isinstance(value, (int, float, bool, np.ndarray)):
        return create_constant(ctx, value, name, dtype)
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return value
    raise UnsupportedOperand(f"cannot convert operand {value!r} to a TensorRT tensor")


def tensor_shape_tensor(
    ctx: ConversionContext,
    tensor: Any,
    name: str,
) -> Any:
    """Return a 1-D INT64/INT32 ITensor holding ``tensor``'s runtime shape."""

    layer = ctx.net.add_shape(tensor)
    layer.name = name
    return layer.get_output(0)


def reshape_dynamic(
    ctx: ConversionContext,
    tensor: Any,
    shape_tensor: Any,
    name: str,
) -> Any:
    """Reshape ``tensor`` using a runtime shape ITensor."""

    layer = ctx.net.add_shuffle(tensor)
    layer.set_input(1, shape_tensor)
    layer.name = name
    return layer.get_output(0)


def prepend_ones(ctx: ConversionContext, tensor: Any, name: str, count: int) -> Any:
    """Prepend ``count`` size-1 dimensions via a shuffle layer.

    Uses ``IShapeLayer`` + concatenation when ``tensor`` has dynamic dims so
    no ``-1`` ever leaks into a static reshape constant.
    """

    import numpy as np

    if count <= 0:
        return tensor
    if not is_dynamic(tensor):
        shape = (1,) * count + tuple(int(dim) for dim in tensor.shape)
        weights = ctx.trt.Weights(np.array(shape, dtype=np.int64))
        constant = ctx.net.add_constant((len(shape),), weights).get_output(0)
        return reshape_dynamic(ctx, tensor, constant, name)

    src_shape = tensor_shape_tensor(ctx, tensor, ctx.unique(f"{name}_src_shape"))
    ones_dtype = np.int64 if src_shape.dtype == ctx.trt.DataType.INT64 else np.int32
    ones = ctx.net.add_constant(
        (count,), ctx.trt.Weights(np.ones((count,), dtype=ones_dtype))
    ).get_output(0)
    concat = ctx.net.add_concatenation([ones, src_shape])
    concat.axis = 0
    concat.name = ctx.unique(f"{name}_target_shape")
    return reshape_dynamic(ctx, tensor, concat.get_output(0), name)


def broadcast(
    ctx: ConversionContext,
    a: Any,
    b: Any,
    a_name: str,
    b_name: str,
):
    """Rank-align two ITensors by prepending size-1 dimensions.

    Elementwise layers broadcast per NumPy rules only once the ranks agree;
    a scalar constant has rank 1 here and needs no further work.
    """

    diff = len(tuple(a.shape)) - len(tuple(b.shape))
    if diff > 0:
        b = prepend_ones(ctx, b, f"{b_name}_broadcast", diff)
    elif diff < 0:
        a = prepend_ones(ctx, a, f"{a_name}_broadcast", -diff)
    return a, b


def static_shape(tensor: Any) -> tuple[int, ...]:
    """The tensor's shape when every dimension is known at build time."""

    shape = tuple(int(dim) for dim in tensor.shape)
    for dim in shape:
        if dim < 0:
            raise UnsupportedOperand(
                f"operation needs static shapes, got {shape}"
            )
    return shape


def positive_dims(dims: Any, rank: int) -> list[int]:
    """Wrap negative dimension indices into ``[0, rank)``."""

    if isinstance(dims, (int, bool)):
        dims = [int(dims)]
    result = []
    for dim in dims:
        dim = int(dim)
        if dim < 0:
            dim += rank
        if not 0 <= dim < rank:
            raise UnsupportedOperand(f"dimension {dim} out of range for rank {rank}")
        result.append(dim)
    return result


def axes_mask(dims: Any) -> int:
    """Bitmask TensorRT reduce/softmax layers expect for a set of axes."""

    mask = 0
    for dim in dims:
        mask |= 1 << int(dim)
    return mask


def reshape_static(
    ctx: ConversionContext,
    tensor: Any,
    name: str,
    dims: tuple[int, ...],
) -> Any:
    """Reshape through a shuffle layer with build-time-known dimensions."""

    layer = ctx.net.add_shuffle(tensor)
    layer.reshape_dims = tuple(int(dim) for dim in dims)
    layer.name = name
    return layer.get_output(0)


def shuffle_permute(
    ctx: ConversionContext,
    tensor: Any,
    name: str,
    permutation: tuple[int, ...],
) -> Any:
    """Transpose through a shuffle layer's dedicated permutation input."""

    layer = ctx.net.add_shuffle(tensor)
    layer.second_transpose = tuple(int(dim) for dim in permutation)
    layer.name = name
    return layer.get_output(0)


def squeeze_dims(
    ctx: ConversionContext,
    tensor: Any,
    name: str,
    dims: Any,
) -> Any:
    """Drop size-1 dimensions listed in ``dims`` (build-time shapes only)."""

    shape = static_shape(tensor)
    drop = set(positive_dims(dims, len(shape)))
    for dim in drop:
        if shape[dim] != 1:
            raise UnsupportedOperand(
                f"cannot squeeze dimension {dim} of size {shape[dim]}"
            )
    kept = [size for index, size in enumerate(shape) if index not in drop]
    if not kept:
        kept = [1]
    return reshape_static(ctx, tensor, name, tuple(kept))


def cast_tensor(
    ctx: ConversionContext,
    tensor: Any,
    name: str,
    dtype: Any,
) -> Any:
    """Element-type change through a cast layer."""

    target = trt_dtype(ctx.trt, dtype)
    if getattr(tensor, "dtype", None) == target:
        return tensor
    layer = ctx.net.add_cast(tensor, target)
    layer.name = name
    return layer.get_output(0)


def add_qdq(
    ctx: ConversionContext,
    tensor: Any,
    scale: Any,
    quant_dtype: Any,
    name: str,
    *,
    axis: int | None = None,
) -> Any:
    """Insert a symmetric ``Quantize -> Dequantize`` pair around ``tensor``.

    Accepts a scalar ``float`` (per-tensor quantization) or a 1-D float32
    NumPy array paired with ``axis`` (per-channel quantization).
    """

    import numpy as np

    orig_dtype = tensor.dtype
    if isinstance(scale, np.ndarray):
        arr = np.ascontiguousarray(scale.astype(np.float32))
        scale_layer = ctx.net.add_constant(tuple(arr.shape), ctx.trt.Weights(arr))
    else:
        scale_layer = ctx.net.add_constant(
            (), ctx.trt.Weights(np.array(float(scale), dtype=np.float32))
        )
    scale_layer.name = ctx.unique(f"{name}_scale")
    scale_t = scale_layer.get_output(0)

    q_layer = ctx.net.add_quantize(tensor, scale_t, quant_dtype)
    q_layer.name = ctx.unique(f"{name}_q")
    if axis is not None:
        q_layer.axis = int(axis)
    dq_layer = ctx.net.add_dequantize(q_layer.get_output(0), scale_t, orig_dtype)
    dq_layer.name = ctx.unique(f"{name}_dq")
    if axis is not None:
        dq_layer.axis = int(axis)
    out = dq_layer.get_output(0)
    if hasattr(ctx, "qdq_tensor_names"):
        ctx.qdq_tensor_names.add(out.name)
    return out


def maybe_qdq_tensor(
    ctx: ConversionContext,
    tensor: Any,
    name: str,
    *,
    role: str = "act",
    channel_axis: int | None = None,
) -> Any:
    """Wrap ``tensor`` in symmetric Q/DQ when strongly-typed INT8/FP8 is active.

    Supports both per-tensor scales and 1-D per-channel weight scales
    (``axis=0`` on transposed ``linear`` weights) when calibrated.
    """

    settings = ctx.settings
    if settings is None:
        return tensor
    precision = getattr(settings, "precision", "fp32")
    if precision not in ("int8", "fp8"):
        return tensor
    trt = ctx.trt
    if precision == "fp8" and not hasattr(trt.DataType, "FP8"):
        return tensor
    st_flag = getattr(
        getattr(trt, "NetworkDefinitionCreationFlag", None), "STRONGLY_TYPED", None
    )
    if st_flag is not None:
        get_flag = getattr(ctx.net, "get_flag", None)
        is_st = bool(get_flag(st_flag)) if callable(get_flag) else True
    else:
        is_st = not hasattr(trt.BuilderFlag, precision.upper())
    if not is_st:
        return tensor

    float_dtypes = (trt.DataType.FLOAT, trt.DataType.HALF)
    if hasattr(trt.DataType, "BF16"):
        float_dtypes = float_dtypes + (trt.DataType.BF16,)
    if getattr(tensor, "dtype", None) not in float_dtypes:
        return tensor
    if hasattr(ctx, "qdq_tensor_names") and tensor.name in ctx.qdq_tensor_names:
        return tensor

    q_dtype = trt.DataType.INT8 if precision == "int8" else trt.DataType.FP8
    qmax = 127.0 if precision == "int8" else 448.0
    user_scales = getattr(settings, "quant_scales", None) or {}
    t_scales = getattr(ctx, "tensor_scales", {})
    c_scales = getattr(ctx, "channel_scales", {})
    t_origin = getattr(ctx, "tensor_origin", {})
    origin = t_origin.get(tensor.name, "")
    node_name = getattr(ctx, "current_node_name", None) or ""

    # Use 1-D per-channel quantization for calibrated weights when axis is set
    # and user did not pin an explicit scalar override.
    if (
        role == "weight"
        and channel_axis == 0
        and origin
        and origin not in user_scales
        and origin in c_scales
        and len(tuple(tensor.shape)) == 2
        and int(tensor.shape[0]) == len(c_scales[origin])
    ):
        return add_qdq(
            ctx,
            tensor,
            c_scales[origin],
            q_dtype,
            ctx.unique(f"{name}_{precision}_pc"),
            axis=0,
        )

    # Prefer exact producer-node scale (user override -> auto-calibrated)
    # before falling back to operand role defaults.
    scale = None
    for key in (origin, tensor.name, name):
        if key and key in user_scales:
            scale = float(user_scales[key])
            break
    if scale is None:
        for key in (origin, tensor.name, name):
            if key and key in t_scales:
                scale = float(t_scales[key])
                break
    if scale is None and node_name in user_scales:
        scale = float(user_scales[node_name])
    if scale is None:
        scale = (6.0 if role == "act" else 1.0) / qmax
    return add_qdq(ctx, tensor, scale, q_dtype, ctx.unique(f"{name}_{precision}"))
