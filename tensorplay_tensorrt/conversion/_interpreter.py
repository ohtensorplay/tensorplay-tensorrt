"""Node-by-node translation of one captured graph into TRT layers.

The interpreter walks the graph in order, keeping every produced ITensor in
an environment keyed by node name.  Each call node resolves its converter by
op name, receives the evaluated operands, and returns the layer's output;
the node's consumers then reference that value through the environment.
Placeholder nodes declare the network inputs from the sample tensors; the
output node marks the network output.

On strongly-typed TensorRT 10/11 networks, ``fp16`` and ``bf16`` cast
floating inputs into half/bfloat16 precision and cast outputs back to
float32; ``int8`` and ``fp8`` insert explicit symmetric Q/DQ pairs around
compute-heavy ops using ``settings.quant_scales`` or sample-derived scales.
"""

from __future__ import annotations

from typing import Any

from ._converter_registry import CONVERTERS, UnsupportedOperator, target_name
from ._conversion_context import ConversionContext
from .converter_utils import add_qdq, cast_tensor, trt_dtype


def _sample_scale(sample: Any, qmax: float) -> float:
    """Compute a safe per-tensor symmetric quantization scale from a sample."""

    try:
        val = float(sample.detach().abs().max().item())
        return max(val / qmax, 1e-6)
    except Exception:
        return 1.0 / qmax


def _quant_dtype_and_qmax(trt: Any, precision: str) -> tuple[Any, float] | None:
    if precision == "int8":
        return trt.DataType.INT8, 127.0
    if precision == "fp8" and hasattr(trt.DataType, "FP8"):
        return trt.DataType.FP8, 448.0
    return None


class Interpreter:
    """Translate one captured graph into layers of one TRT network."""

    def __init__(
        self,
        network: Any,
        example_inputs: list[Any],
        settings: Any,
        trt: Any,
        auto_scales: dict[str, float] | None = None,
        channel_scales: dict[str, Any] | None = None,
        col_absmax: dict[str, Any] | None = None,
    ) -> None:
        self.ctx = ConversionContext(network, settings, trt)
        if auto_scales:
            self.ctx.tensor_scales.update(auto_scales)
        if channel_scales:
            self.ctx.channel_scales.update(channel_scales)
        if col_absmax:
            self.ctx.col_absmax.update(col_absmax)
        self.example_inputs = list(example_inputs)
        self.env: dict[str, Any] = {}
        self._input_index = 0
        self._q_scales: dict[str, float] = {}
        self._input_orig_dtypes: list[str] = []
        self.frozen_indices: list[int] = []
        self.active_indices: list[int] = []
        self.frozen_weight_names: list[str] = []
        self.frozen_weight_dtypes: dict[str, str] = {}

    def run(self, graph_module: Any) -> Any:
        """Translate the whole graph; returns the marked output ITensor."""

        output_value = None
        for node in graph_module.graph.nodes:
            if node.op == "placeholder":
                self.env[node.name] = self._placeholder(node)
            elif node.op == "output":
                output_value = self._output(node, graph_module)
            elif node.op in ("call_function", "call_method"):
                self.env[node.name] = self._call(node)
            else:
                raise UnsupportedOperator(
                    f"unsupported node kind {node.op!r} (node {node.name!r})"
                )
        if output_value is None:
            raise ValueError("graph produced no output")
        return output_value

    def _should_freeze(self, node_name: str, sample: Any) -> bool:
        fw = getattr(self.ctx.settings, "freeze_weights", False)
        if not fw:
            return False
        dyn = self.ctx.settings.dynamic_shapes or {}
        if node_name in dyn:
            return False
        if isinstance(fw, (tuple, list, set, frozenset)):
            return node_name in fw
        # freeze_weights=True freezes nn.Parameter inputs automatically.
        try:
            import tensorplay as tp

            if isinstance(sample, tp.nn.Parameter):
                return True
        except Exception:
            pass
        return False

    def _placeholder(self, node: Any) -> Any:
        if self._input_index >= len(self.example_inputs):
            raise ValueError(f"placeholder {node.name!r} has no example input")
        idx = self._input_index
        sample = self.example_inputs[idx]
        self._input_index += 1
        shape = tuple(int(dim) for dim in sample.shape)
        dtype_stem = str(sample.dtype).rsplit(".", 1)[-1]
        self._input_orig_dtypes.append(dtype_stem)
        precision = self.ctx.settings.precision

        # Offline weight constant folding: bake frozen placeholders as named
        # IConstantLayer nodes so TRT folds FP4/FP8/INT8 quantization at build
        # time AND enables true in-place Runner.refit(weights)!
        if self._should_freeze(node.name, sample):
            import numpy as np

            self.frozen_indices.append(idx)
            self.frozen_weight_names.append(node.name)
            arr = sample.detach().cpu().numpy()
            target_stem = dtype_stem
            if precision in ("fp16", "int8", "fp8", "fp4") and dtype_stem in (
                "float32",
                "float64",
            ):
                arr = np.ascontiguousarray(arr.astype(np.float16))
                target_stem = "float16"
            elif (
                precision == "bf16"
                and dtype_stem in ("float32", "float64")
                and hasattr(self.ctx.trt.DataType, "BF16")
            ):
                arr = np.ascontiguousarray(arr.astype(np.float32))
                target_stem = "bfloat16"
            else:
                if dtype_stem == "float64":
                    arr = np.ascontiguousarray(arr.astype(np.float32))
                    target_stem = "float32"
                else:
                    arr = np.ascontiguousarray(arr)
            self.frozen_weight_dtypes[node.name] = target_stem
            self.ctx.frozen_arrays[node.name] = arr
            self.ctx.pinned_buffers.append(arr)

            trt_w = self.ctx.trt.Weights(arr)
            layer = self.ctx.net.add_constant(tuple(arr.shape), trt_w)
            layer.name = node.name
            if hasattr(self.ctx.net, "set_weights_name"):
                self.ctx.net.set_weights_name(trt_w, node.name)
            tensor = layer.get_output(0)
            if target_stem == "bfloat16":
                tensor = cast_tensor(
                    self.ctx, tensor, f"{node.name}_bf16", "bfloat16"
                )
            if precision in ("int8", "fp8") and dtype_stem in (
                "float16",
                "bfloat16",
                "float32",
                "float64",
            ):
                qinfo = _quant_dtype_and_qmax(self.ctx.trt, precision)
                if qinfo is not None:
                    _q_dtype, qmax = qinfo
                    user_scales = self.ctx.settings.quant_scales or {}
                    scale = (
                        float(user_scales[node.name])
                        if node.name in user_scales
                        else _sample_scale(sample, qmax)
                    )
                    self._q_scales[node.name] = scale
                    self.ctx.tensor_scales.setdefault(node.name, scale)
                    self.ctx.tensor_scales[tensor.name] = self.ctx.tensor_scales[node.name]
            self.ctx.tensor_origin[tensor.name] = node.name
            return tensor

        self.active_indices.append(idx)
        dyn = self.ctx.settings.dynamic_shapes
        if dyn and node.name in dyn:
            lo, _opt, hi = dyn[node.name]
            shape = tuple(
                -1 if int(a) != int(b) else int(d)
                for d, a, b in zip(shape, lo, hi)
            )
        tensor = self.ctx.net.add_input(
            node.name, trt_dtype(self.ctx.trt, sample.dtype), shape
        )
        # Strongly-typed FP16 / BF16, and FP16 activation backbone for INT8 / FP8:
        # cast floating inputs into half/bfloat16 so non-GEMM ops (residual adds,
        # silu, RoPE, SDPA) stay on fast Tensor Cores instead of FP32.
        if precision in ("fp16", "int8", "fp8", "fp4") and dtype_stem in ("float32", "float64"):
            tensor = cast_tensor(self.ctx, tensor, f"{node.name}_fp16", "float16")
        elif (
            precision == "bf16"
            and dtype_stem in ("float32", "float64")
            and hasattr(self.ctx.trt.DataType, "BF16")
        ):
            tensor = cast_tensor(self.ctx, tensor, f"{node.name}_bf16", "bfloat16")

        if precision in ("int8", "fp8") and dtype_stem in (
            "float16",
            "bfloat16",
            "float32",
            "float64",
        ):
            qinfo = _quant_dtype_and_qmax(self.ctx.trt, precision)
            if qinfo is not None:
                _q_dtype, qmax = qinfo
                user_scales = self.ctx.settings.quant_scales or {}
                scale = (
                    float(user_scales[node.name])
                    if node.name in user_scales
                    else _sample_scale(sample, qmax)
                )
                self._q_scales[node.name] = scale
                # Record scale on both the logical placeholder name and the cast
                # ITensor name so per-layer Q/DQ in linear/matmul uses calibrated
                # ranges without quantizing norm weights or RoPE tables!
                self.ctx.tensor_scales.setdefault(node.name, scale)
                self.ctx.tensor_scales[tensor.name] = self.ctx.tensor_scales[node.name]
        self.ctx.tensor_origin[tensor.name] = node.name
        return tensor

    def _fetch(self, value: Any) -> Any:
        """Evaluate one node argument: a produced value or a literal."""

        if isinstance(value, list):
            return [self._fetch(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._fetch(item) for item in value)
        key = getattr(value, "name", None)
        if key is not None and key in self.env:
            return self.env[key]
        return value

    def _call(self, node: Any) -> Any:
        name = target_name(node)
        converter = CONVERTERS.get(name)
        if converter is None:
            raise UnsupportedOperator(
                f"conversion of operation {name!r} (node {node.name!r}) "
                "is not supported"
            )
        self.ctx.current_node_name = node.name
        args = [self._fetch(arg) for arg in node.args]
        kwargs = {key: self._fetch(value) for key, value in node.kwargs.items()}
        out = converter(self.ctx, node.target, args, kwargs, node.name)
        # Track the logical graph producer name on emitted ITensors so
        # downstream Q/DQ layers match auto-calibrated per-node scales.
        if hasattr(out, "name"):
            self.ctx.tensor_origin[out.name] = node.name
        return out

    def _output(self, node: Any, graph_module: Any) -> Any:
        precision = self.ctx.settings.precision
        trt = self.ctx.trt

        def _finalize(key: str, tensor: Any) -> Any:
            # In fp16/bf16 mode, cast back to float32 when the region received
            # float32/float64 inputs so callers observe the eager dtype.
            had_fp32_input = any(
                d in ("float32", "float64") for d in self._input_orig_dtypes
            )
            if had_fp32_input:
                if (
                    precision in ("fp16", "int8", "fp8", "fp4")
                    and getattr(tensor, "dtype", None) == trt.DataType.HALF
                ):
                    tensor = cast_tensor(
                        self.ctx,
                        tensor,
                        self.ctx.unique(f"{key}_fp32"),
                        "float32",
                    )
                elif (
                    precision == "bf16"
                    and hasattr(trt.DataType, "BF16")
                    and getattr(tensor, "dtype", None) == trt.DataType.BF16
                ):
                    tensor = cast_tensor(
                        self.ctx,
                        tensor,
                        self.ctx.unique(f"{key}_fp32"),
                        "float32",
                    )
            if getattr(tensor, "is_network_input", False):
                sh = self.ctx.net.add_shuffle(tensor)
                sh.name = self.ctx.unique(f"{key}_identity_out")
                tensor = sh.get_output(0)
            self.ctx.net.mark_output(tensor)
            return tensor

        values = node.args[0]
        if isinstance(values, (list, tuple)):
            tensors = []
            for value in values:
                key = getattr(value, "name", None)
                if key not in self.env:
                    raise ValueError(f"output {key!r} was never produced")
                tensors.append(_finalize(key, self.env[key]))
            if len(tensors) == 1:
                return tensors[0]
            return tuple(tensors)
        key = getattr(values, "name", None)
        if key not in self.env:
            raise ValueError(f"output {key!r} was never produced")
        return _finalize(key, self.env[key])
