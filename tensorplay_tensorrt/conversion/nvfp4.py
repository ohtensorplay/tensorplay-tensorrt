"""Offline E4M3 (FP8) and block-16 E2M1 (NVFP4) bit-packing utilities.

Packs 2-D floating-point weight matrices ``(N, K)`` (``K % 16 == 0``) into
contiguous 4-bit nibbles (``uint8[N, K // 2]``) plus per-block FP8 E4M3
scales (``uint8[N, K // 16]``) and a scalar FP32 double-quantization scale,
matching TensorRT 10.8+/11.x Blackwell NVFP4 double-dequantize kernels.
"""

from __future__ import annotations

import numpy as np

__all__ = ["decode_fp8_e4m3", "encode_fp8_e4m3", "pack_nvfp4_block16"]

_FP4_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def encode_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Encode float32 array to IEEE/OCP FP8 E4M3FN raw ``uint8`` bytes."""

    arr = np.clip(np.asarray(x, dtype=np.float32), -448.0, 448.0)
    sign = (arr < 0).astype(np.uint8) << 7
    ax = np.abs(arr)
    out = np.zeros(arr.shape, dtype=np.uint8)

    normal = ax >= (2.0**-6)
    if np.any(normal):
        m, e = np.frexp(ax[normal])  # ax = m * 2^e, m in [0.5, 1.0)
        m2 = m * 2.0
        e2 = e - 1
        mant = np.round((m2 - 1.0) * 8.0).astype(np.int32)
        carry = mant == 8
        mant = np.where(carry, 0, mant)
        e2 = np.where(carry, e2 + 1, e2)
        exp_bits = np.clip(e2 + 7, 1, 15)
        # Max E4M3FN value is exp=15, mant=6 (448.0); mant=7 is NaN.
        mant = np.where((exp_bits == 15) & (mant > 6), 6, mant)
        out[normal] = (exp_bits.astype(np.uint8) << 3) | mant.astype(np.uint8)

    sub = (~normal) & (ax > 0)
    if np.any(sub):
        out[sub] = np.clip(np.round(ax[sub] / (2.0**-9)), 0, 7).astype(np.uint8)
    return np.ascontiguousarray(sign | out)


def decode_fp8_e4m3(u: np.ndarray) -> np.ndarray:
    """Decode raw ``uint8`` FP8 E4M3FN bytes back to float32."""

    u8 = np.asarray(u, dtype=np.uint8)
    s = np.where((u8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    e = ((u8 >> 3) & 0xF).astype(np.int32)
    m = (u8 & 0x7).astype(np.float32)
    return s * np.where(e == 0, m * (2.0**-9), (1.0 + m / 8.0) * (2.0 ** (e - 7)))


def pack_nvfp4_block16(
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pack ``(N, K)`` float matrix into Blackwell block-16 NVFP4 constants.

    Returns ``(packed_fp4_u8, block_scales_fp8_u8, global_scale_f32)``.
    """

    wf = np.asarray(weight, dtype=np.float32)
    if wf.ndim != 2 or wf.shape[1] % 16 != 0:
        raise ValueError(
            f"NVFP4 block-16 packing expects 2-D weight with K % 16 == 0, "
            f"got shape {wf.shape}"
        )
    n_out, k_in = wf.shape
    blk = wf.reshape(n_out, k_in // 16, 16)
    bmax = np.maximum(np.abs(blk).max(axis=2), 1e-6)
    # Keep block scales comfortably in normal FP8 E4M3 range [0.02 .. 128].
    global_scale = max(float(bmax.max()) / (6.0 * 128.0), 1e-6)
    s_u8 = encode_fp8_e4m3(np.maximum(bmax / (6.0 * global_scale), 2.0**-6))
    s_dec = np.maximum(decode_fp8_e4m3(s_u8), 1e-6) * global_scale

    norm = blk / s_dec[:, :, None]
    sign = (norm < 0).astype(np.uint8) << 3
    idx = np.argmin(
        np.abs(np.abs(norm)[..., None] - _FP4_MAG[None, None, None, :]),
        axis=-1,
    ).astype(np.uint8)
    codes = (sign | idx).reshape(n_out, k_in)
    # Pack two 4-bit E2M1 nibbles per byte (low nibble = even col, high = odd).
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return (
        np.ascontiguousarray(packed),
        np.ascontiguousarray(s_u8),
        float(global_scale),
    )
