"""Single import point for the tensorrt bindings."""

from __future__ import annotations

from typing import Any

_MODULE: Any = None
_LOGGER: Any = None


def _trt() -> Any:
    global _MODULE
    if _MODULE is None:
        import tensorrt

        _MODULE = tensorrt
    return _MODULE


def _trt_logger() -> Any:
    global _LOGGER
    if _LOGGER is None:
        trt = _trt()
        _LOGGER = trt.Logger(trt.Logger.WARNING)
    return _LOGGER
