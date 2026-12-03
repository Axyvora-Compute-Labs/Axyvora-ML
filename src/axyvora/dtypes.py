"""Data types.

Axyvora uses NumPy dtypes directly, so ``ax.float32 is numpy.float32``.  The
*default* floating dtype (used when converting Python floats/lists) is
``float32``, matching common deep-learning practice.
"""

from __future__ import annotations

import builtins as _b
from typing import Any

import numpy as np

__all__ = [
    "round_to_bfloat16",
    "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "bool_",
    "complex64", "complex128", "get_default_dtype", "set_default_dtype", "is_floating",
    "is_integer", "to_dtype", "infer_dtype", "result_dtype_for_scalar",
]

float16 = np.float16
float32 = np.float32
float64 = np.float64
int8 = np.int8
int16 = np.int16
int32 = np.int32
int64 = np.int64
uint8 = np.uint8
bool_ = np.bool_
complex64 = np.complex64
complex128 = np.complex128

# PyTorch-style aliases
half = float16
double = float64
long = int64

_DEFAULT_FLOAT = np.dtype(np.float32)
_DEFAULT_INT = np.dtype(np.int64)

_ALIASES = {
    "float": np.float32, "double": np.float64, "half": np.float16, "long": np.int64,
    "int": np.int64, "bool": np.bool_,
}


def get_default_dtype() -> np.dtype:
    """Return the default floating point dtype (``float32`` unless changed)."""
    return _DEFAULT_FLOAT


def set_default_dtype(dtype: Any) -> None:
    """Set the default floating point dtype (must be a floating type)."""
    global _DEFAULT_FLOAT
    d = to_dtype(dtype)
    if d.kind != "f":
        raise TypeError(f"default dtype must be floating point, got {d}")
    _DEFAULT_FLOAT = d


def to_dtype(dtype: Any) -> np.dtype:
    """Normalise anything dtype-like (string, NumPy type, ...) to ``np.dtype``."""
    if isinstance(dtype, np.dtype):
        return dtype
    if isinstance(dtype, str) and dtype in _ALIASES:
        return np.dtype(_ALIASES[dtype])
    return np.dtype(dtype)


def is_floating(dtype: Any) -> bool:
    return to_dtype(dtype).kind in "fc"


def is_integer(dtype: Any) -> bool:
    return to_dtype(dtype).kind in "iu"


def infer_dtype(arr: np.ndarray) -> np.dtype:
    """dtype used when a tensor is built from Python data (lists / scalars)."""
    kind = arr.dtype.kind
    if kind == "f":
        return _DEFAULT_FLOAT
    if kind == "i":
        return _DEFAULT_INT
    if kind == "c":
        return np.dtype(np.complex64) if _DEFAULT_FLOAT == np.float32 else np.dtype(np.complex128)
    return arr.dtype


def result_dtype_for_scalar(value: Any, ref: np.dtype) -> np.dtype:
    """dtype for a Python scalar combined with a tensor of dtype ``ref``.

    Python scalars are *weakly typed* (as in JAX / NumPy 2): ``float32 * 2.0``
    stays ``float32`` and ``int64 + 1.5`` becomes the default float dtype.
    """
    if isinstance(value, _b.bool):
        return ref
    if isinstance(value, (_b.int, np.integer)):
        return ref if ref.kind in "iufc" else _DEFAULT_INT
    if isinstance(value, (_b.float, np.floating)):
        return ref if ref.kind in "fc" else _DEFAULT_FLOAT
    if isinstance(value, (_b.complex, np.complexfloating)):
        return ref if ref.kind == "c" else np.dtype(np.complex64)
    return np.asarray(value).dtype


def round_to_bfloat16(x: Any) -> np.ndarray:
    """Round float32 values to the nearest bfloat16 (ties to even), returned as float32.

    NumPy has no bfloat16 dtype, so bfloat16 *compute* is unavailable; this simulates
    its precision (8 exponent bits, 8 significand bits) for numerical studies.
    NaN and infinities are preserved.
    """
    a = np.asarray(x, dtype=np.float32)
    bits = a.view(np.uint32).astype(np.uint64)
    # unsigned constants: NumPy 1.x promotes uint64 with a Python int to float64 for 0-d arrays
    one, half, shift = np.uint64(1), np.uint64(0x7FFF), np.uint64(16)
    rounded = (((bits + half + ((bits >> shift) & one)) >> shift) << shift).astype(np.uint32)
    out = rounded.view(np.float32)
    return np.where(np.isnan(a), a, out)
