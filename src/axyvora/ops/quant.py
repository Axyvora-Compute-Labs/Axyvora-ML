"""Quantized kernels (part of the core runtime: no ``nn`` dependency).

* ``Dequantize`` — ``q.astype(float) * scale`` (weight-only quantization).
* ``Int8Linear`` — a linear layer computed in integer arithmetic: activations are
  quantized to int8 (dynamically per row, or with a calibrated static scale), multiplied
  with int8 weights with exact integer accumulation, and the int32 result is rescaled
  (``y = s_x * s_w * (q_x @ q_w^T) + b``).

NumPy has no int8 GEMM kernels, so the integer product is computed with float32 BLAS on
int8-valued operands: every partial sum of ``K <= 1040`` products of magnitude
``<= 127 * 127`` is an integer below 2^24 and therefore exact in float32. Longer
reductions are split into blocks of 1040 whose exact results are summed in int64. The
result equals an int32 matrix product bit for bit (tested).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._tensor import Function
from ._helpers import xp_of

__all__ = ["Dequantize", "Int8Linear", "quantize_rows", "int8_matmul", "EXACT_K"]

EXACT_K = 1040  # 1040 * 127 * 127 = 16,774,160 < 2**24


class Dequantize(Function):
    """``q.astype(float32) * scale`` (kept un-folded in exported graphs)."""

    differentiable = False

    @staticmethod
    def forward(ctx, q, scale):
        return q.astype(scale.dtype) * scale


def quantize_rows(x: Any, static_scale: float = 0.0) -> tuple[Any, Any]:
    """Symmetric int8 quantization of a 2-D array: per-row scales (or one static scale)."""
    xp = xp_of(x)
    if static_scale > 0:
        scale = xp.full((x.shape[0], 1), static_scale, dtype=np.float32)
    else:
        amax = xp.abs(x).max(axis=1, keepdims=True).astype(np.float32)
        scale = xp.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = xp.clip(xp.rint(x / scale), -127, 127).astype(np.int8)
    return q, scale


def int8_matmul(a: Any, b_t: Any) -> Any:
    """Exact ``int32`` product ``a @ b_t.T`` of int8 matrices ``a (M, K)``, ``b_t (N, K)``."""
    xp = xp_of(a)
    k = a.shape[1]
    if k <= EXACT_K:
        return (a.astype(np.float32) @ b_t.astype(np.float32).T).astype(np.int32)
    acc = xp.zeros((a.shape[0], b_t.shape[0]), dtype=np.int64)
    for s in range(0, k, EXACT_K):
        acc += (a[:, s:s + EXACT_K].astype(np.float32) @ b_t[:, s:s + EXACT_K].astype(np.float32).T).astype(np.int64)
    return acc.astype(np.int32)


class Int8Linear(Function):
    """``y = dequant(quant(x) @ q_w^T) + b`` with int8 operands and int32 accumulation.

    Inputs: ``x (..., K)`` float, ``q_w (N, K)`` int8, ``w_scale (N,)`` float32, optional bias ``(N,)``.
    ``act_scale > 0`` uses a static (calibrated) activation scale, otherwise per-row dynamic scales.
    """

    differentiable = False

    @staticmethod
    def forward(ctx, x, q_w, w_scale, *bias, act_scale):
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        q_x, s_x = quantize_rows(x2, act_scale)
        acc = int8_matmul(q_x, q_w)
        out = acc.astype(np.float32) * (s_x * w_scale.reshape(1, -1))
        if bias:
            out += bias[0]
        return out.astype(x.dtype, copy=False).reshape(lead + (q_w.shape[0],))
