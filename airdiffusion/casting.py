"""Torch-free dtype conversion on raw little-endian bytes (numpy only).

Used when a checkpoint tensor's stored dtype differs from the dtype the model runs in (for
example fp32 text-encoder weights run in bf16, or a few norms a model keeps in fp32). The
conversion happens on reader threads while the bytes land in host memory, so the GPU always
receives tensors that are already in their final dtype. Rounding matches PyTorch (IEEE
round-to-nearest-even, NaN -> canonical quiet NaN for bf16).
"""

from __future__ import annotations

import numpy as np

from .st_index import DTYPE_SIZES

_NP = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "U16": np.uint16,
    "U32": np.uint32,
    "U64": np.uint64,
    "BOOL": np.uint8,
}

CASTABLE = {"F64", "F32", "F16", "BF16"}


def can_cast(src: str, dst: str) -> bool:
    return src == dst or (src in CASTABLE and dst in CASTABLE)


def _to_f32(raw: np.ndarray, src: str) -> np.ndarray:
    if src == "F32":
        return raw.view(np.float32)
    if src == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if src == "F16":
        return raw.view(np.float16).astype(np.float32)
    if src == "F64":
        return raw.view(np.float64).astype(np.float32)
    raise TypeError(f"cannot convert from {src}")


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 bit pattern with round-to-nearest-even (same as c10::BFloat16)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    out = ((u + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan = np.isnan(x)
    if nan.any():
        out[nan] = np.uint16(0x7FC0)
    return out


def convert_into(raw: np.ndarray, src: str, dst_view: np.ndarray, dst: str) -> None:
    """Convert ``raw`` (uint8 bytes of dtype ``src``) into ``dst_view`` (uint8 bytes of dtype ``dst``)."""
    if src == dst:
        dst_view[:] = raw
        return
    if not can_cast(src, dst):
        raise TypeError(
            f"airdiffusion cannot convert checkpoint dtype {src} to {dst}. "
            "Quantized (fp8/int) checkpoints are intentionally not supported - use the full-precision weights."
        )
    n_src = raw.nbytes // DTYPE_SIZES[src]
    if dst_view.nbytes != n_src * DTYPE_SIZES[dst]:
        raise ValueError("convert_into: size mismatch")
    if dst == "F64" and src == "F32":
        dst_view.view(np.float64)[:] = raw.view(np.float32).astype(np.float64)
        return
    f32 = _to_f32(raw, src)
    if dst == "F32":
        dst_view.view(np.float32)[:] = f32
    elif dst == "BF16":
        dst_view.view(np.uint16)[:] = f32_to_bf16_bits(f32)
    elif dst == "F16":
        dst_view.view(np.float16)[:] = f32.astype(np.float16)
    elif dst == "F64":
        dst_view.view(np.float64)[:] = f32.astype(np.float64)
    else:  # pragma: no cover - guarded by can_cast
        raise TypeError(dst)
