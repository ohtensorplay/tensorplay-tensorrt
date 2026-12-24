"""Optional C++20 native TensorRT + CUDA Graph dispatch binding.

Compiles ``csrc/trt_fast_runtime.cpp`` once on demand into the local cache
when ``g++``, ``NvInfer.h``, and ``libnvinfer.so`` are available, providing
direct C++20 ``enqueueV3`` and ``cudaGraphLaunch`` dispatch with automatic
Python fallback when C++ headers are absent.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

__all__ = ["CppTrtHandle", "cpp_runtime_available", "load_cpp_lib"]

log = logging.getLogger(__name__)

_CACHED_LIB: Any = None
_TRIED_BUILD = False

_INCLUDE_CANDIDATES = (
    "/usr/include/x86_64-linux-gnu",
    "/usr/include/aarch64-linux-gnu",
    "/usr/local/include",
    "/usr/local/cuda/include",
)

_LIB_CANDIDATES = (
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/usr/local/lib",
    "/usr/local/cuda/lib64",
)


def _find_nvinfer_header() -> str | None:
    for d in _INCLUDE_CANDIDATES:
        if os.path.isfile(os.path.join(d, "NvInfer.h")):
            return d
    return None


def _find_nvinfer_lib_dir() -> str | None:
    for d in _LIB_CANDIDATES:
        if os.path.isfile(os.path.join(d, "libnvinfer.so")):
            return d
    return None


def load_cpp_lib(cache_dir: str | None = None) -> Any | None:
    """Build (if needed) and load ``libtp_trt_cpp_v2.so``, or return ``None``."""

    global _CACHED_LIB, _TRIED_BUILD
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    if _TRIED_BUILD:
        return None
    _TRIED_BUILD = True

    gxx = shutil.which("g++")
    inc = _find_nvinfer_header()
    lib_dir = _find_nvinfer_lib_dir()
    if not gxx or not inc or not lib_dir:
        return None

    src = Path(__file__).resolve().parent.parent / "csrc" / "trt_fast_runtime.cpp"
    if not src.is_file():
        return None

    out_dir = Path(
        cache_dir
        or os.path.join(os.path.expanduser("~"), ".cache", "tensorplay-tensorrt")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / "libtp_trt_cpp_v2.so"

    if not so_path.is_file() or so_path.stat().st_mtime < src.stat().st_mtime:
        cmd = [
            gxx,
            "-O3",
            "-std=c++20",
            "-shared",
            "-fPIC",
            str(src),
            f"-I{inc}",
            "-I/usr/local/cuda/include",
            f"-L{lib_dir}",
            "-L/usr/local/cuda/lib64",
            f"-Wl,-rpath,{lib_dir}:/usr/local/cuda/lib64",
            "-lnvinfer",
            "-lcudart",
            "-o",
            str(so_path),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except Exception:
            log.debug("failed to compile C++20 TRT runtime", exc_info=True)
            return None

    try:
        lib = ctypes.CDLL(str(so_path))
        lib.tp_trt_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.tp_trt_create.restype = ctypes.c_void_p
        lib.tp_trt_destroy.argtypes = [ctypes.c_void_p]
        lib.tp_trt_destroy.restype = None
        for fn_name in ("tp_trt_enqueue_v3", "tp_trt_run_graphed"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
            ]
            fn.restype = ctypes.c_int
        _CACHED_LIB = lib
        return lib
    except Exception:
        log.debug("failed to load C++20 TRT runtime library", exc_info=True)
        return None


def cpp_runtime_available() -> bool:
    return load_cpp_lib() is not None


class CppTrtHandle:
    """Thin RAII wrapper around the C++20 ``CppTrtRunner`` handle."""

    def __init__(
        self,
        engine_bytes: bytes,
        io_names: list[str],
        cache_dir: str | None = None,
    ) -> None:
        lib = load_cpp_lib(cache_dir)
        if lib is None:
            raise RuntimeError("C++20 TRT runtime unavailable")
        self._lib = lib
        buf = ctypes.create_string_buffer(engine_bytes, len(engine_bytes))
        self._handle = lib.tp_trt_create(
            ctypes.cast(buf, ctypes.c_void_p), len(engine_bytes)
        )
        if not self._handle:
            raise RuntimeError("C++20 tp_trt_create failed")
        self._n_io = len(io_names)
        encoded = [n.encode("utf-8") for n in io_names]
        self._c_names = (ctypes.c_char_p * self._n_io)(*encoded)
        self._c_ptrs = (ctypes.c_void_p * self._n_io)()

    def enqueue_v3(self, ptrs: list[int], cuda_stream: int) -> None:
        for i, ptr in enumerate(ptrs):
            self._c_ptrs[i] = ptr
        rc = self._lib.tp_trt_enqueue_v3(
            self._handle,
            self._n_io,
            self._c_names,
            self._c_ptrs,
            int(cuda_stream),
        )
        if rc != 0:
            raise RuntimeError(f"C++20 TensorRT enqueueV3 failed with code {rc}")

    def run_graphed(self, ptrs: list[int], cuda_stream: int) -> None:
        for i, ptr in enumerate(ptrs):
            self._c_ptrs[i] = ptr
        rc = self._lib.tp_trt_run_graphed(
            self._handle,
            self._n_io,
            self._c_names,
            self._c_ptrs,
            int(cuda_stream),
        )
        if rc != 0:
            raise RuntimeError(f"C++20 TensorRT cudaGraphLaunch failed with code {rc}")

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib:
            try:
                lib.tp_trt_destroy(handle)
            except Exception:
                pass
            self._handle = None
