"""TensorRT compiler backend for TensorPlay (v0.4.0).

Registering through the ``tensorplay_compiler_backends`` entry-point group
makes the backend discoverable by name: after installing this package,
``tensorplay.compile(model, backend="tensorrt")`` drives NVIDIA TensorRT.
"""

from .backend import backend
from .calibration import (
    calibrate_callable,
    calibrate_graph,
    calibrate_graph_detailed,
    calibrate_graph_full,
)
from .quant_spec import QuantSpec
from .runtime.cpp_runtime import cpp_runtime_available
from .runtime.engine_cache import load_engine_artifact, save_engine_artifact
from .runtime.runner import Runner, load_runner
from .settings import CompilationSettings

TensorRTSettings = CompilationSettings

__all__ = [
    "backend",
    "CompilationSettings",
    "TensorRTSettings",
    "QuantSpec",
    "Runner",
    "load_runner",
    "save_engine_artifact",
    "load_engine_artifact",
    "calibrate_graph",
    "calibrate_graph_detailed",
    "calibrate_graph_full",
    "calibrate_callable",
    "cpp_runtime_available",
]
__version__ = "0.4.0"
