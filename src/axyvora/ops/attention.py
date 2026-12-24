"""Fused, memory-efficient scaled dot-product attention.

``Attention(q, k, v[, mask]; scale, causal)`` computes
``softmax(q @ k^T * scale + mask) @ v`` over the last two axes as one
primitive:

* the forward pass processes the queries in blocks, so the score matrix is
  never materialised for more than ``_BLOCK_ELEMS`` elements at a time
  (attention memory is O(block * Lk) instead of O(Lq * Lk));
* grouped-query attention (fewer key/value heads than query heads, at axis -3)
  is handled by broadcasting, without copying keys and values per group; other
  leading axes broadcast as in ``matmul``;
* ``causal=True`` masks future keys with the convention used by KV-caches:
  query ``i`` sits at absolute position ``i + Lk - Lq``;
* the backward pass is written with differentiable tensor operations, so the
  op supports higher-order gradients like every other Axyvora primitive.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .._state import STATE
from .._tensor import Function, Tensor, _make
from ._helpers import matmul, unbroadcast, xp_of

_BLOCK_ELEMS = 1 << 22  # max score-matrix elements materialised per block


def _grouped(q: Any, k: Any) -> tuple[int, int]:
    """(kv_heads, group size) when q has more heads than k at axis -3, else (0, 1).

    A size of 1 on either side is ordinary broadcasting: one set of queries for every batch row, or
    one key/value head shared by all query heads."""
    if q.ndim >= 3 and k.ndim >= 3 and q.shape[-3] != k.shape[-3] and 1 not in (q.shape[-3], k.shape[-3]):
        hq, hk = q.shape[-3], k.shape[-3]
        if hk == 0 or hq % hk:
            raise ValueError(f"query heads ({hq}) must be a multiple of key/value heads ({hk})")
        return hk, hq // hk
    return 0, 1


def _neg(dtype: Any) -> float:
    return float(np.finfo(dtype).min) if np.dtype(dtype).kind == "f" else -1e9


def _unb(arr: Any, shape: tuple) -> Tensor:
    """Sum an array down to ``shape`` (reverse broadcasting) and wrap it as a tensor."""
    nd = arr.ndim - len(shape)
    axes = tuple(range(nd)) + tuple(i + nd for i, s in enumerate(shape) if s == 1 and arr.shape[i + nd] != 1)
    if axes:
        arr = arr.sum(axis=axes, keepdims=True)
    return _make(arr.reshape(shape))


def _group_mask(xp: Any, mask: Any, hk: int, g: int) -> Any:
    """Mask with a head axis (-3) of size Hk*G or 1 -> grouped layout (..., Hk|1, G|1, Lq, Lk)."""
    if mask.shape[-3] == hk * g:
        return mask.reshape(mask.shape[:-3] + (hk, g) + mask.shape[-2:])
    return xp.expand_dims(mask, -3)


def attention_forward(q: Any, k: Any, v: Any, mask: Any, scale: float, causal: bool, keep_probs: bool = False) -> Any:
    """Blocked attention; with ``keep_probs`` also returns the (grouped-layout) probabilities for backward."""
    xp = xp_of(q)
    hk, g = _grouped(q, k)
    lq, lk = q.shape[-2], k.shape[-2]
    if hk:  # (..., Hk*G, Lq, D) -> (..., Hk, G, Lq, D); k, v -> (..., Hk, 1, Lk, D)
        q = q.reshape(q.shape[:-3] + (hk, g) + q.shape[-2:])
        k = xp.expand_dims(k, -3)
        v = xp.expand_dims(v, -3)
        if mask is not None and mask.ndim >= 3:
            mask = _group_mask(xp, mask, hk, g)
    kt = xp.swapaxes(k, -1, -2)
    batch = np.broadcast_shapes(q.shape[:-2], k.shape[:-2], () if mask is None else mask.shape[:-2])
    block = max(1, min(lq, (STATE.attention_block or _BLOCK_ELEMS) // max(1, math.prod(batch) * lk)))
    out_dtype = np.result_type(q.dtype, k.dtype, v.dtype)
    out_shape = np.broadcast_shapes(batch, v.shape[:-2]) + (lq, v.shape[-1])
    out = xp.empty(out_shape, dtype=out_dtype) if lk else xp.zeros(out_shape, dtype=out_dtype)
    neg = _neg(out_dtype)
    offset = lk - lq
    probs = None
    if keep_probs:
        probs = xp.empty(batch + (lq, lk), dtype=out_dtype)
    if lk == 0:  # nothing to attend to: a sum over no values
        lq = 0
    for s in range(0, lq, block):
        e = min(lq, s + block)
        scores = matmul(q[..., s:e, :], kt) * scale
        if causal:
            rows = xp.arange(s, e)[:, None] + offset
            scores = xp.where(xp.arange(lk)[None, :] <= rows, scores, neg)
        if mask is not None:
            m = mask[..., s:e, :] if mask.ndim >= 2 and mask.shape[-2] == lq and lq > 1 else mask
            if m.dtype == np.bool_:
                scores = xp.where(m, scores, neg)
            else:  # additive masks often hold the dtype's minimum: clamp instead of overflowing to -inf,
                with np.errstate(over="ignore"):  # which would turn a fully masked row into NaN
                    scores = xp.maximum(scores + m, neg)
        scores -= scores.max(axis=-1, keepdims=True)
        xp.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        if probs is not None:
            probs[..., s:e, :] = scores
        out[..., s:e, :] = matmul(scores, v)
    if hk:
        out = out.reshape(out.shape[:-4] + (hk * g,) + out.shape[-2:])
    return (out, probs) if keep_probs else out


def _fast_backward(q: Any, k: Any, v: Any, g: Any, p: Any, scale: float, mask: Any) -> list:
    """First-order gradients from the probabilities saved by the forward pass (array code)."""
    xp = xp_of(q)
    hk, grp = _grouped(q, k)
    if hk:
        q = q.reshape(q.shape[:-3] + (hk, grp) + q.shape[-2:])
        g = g.reshape(g.shape[:-3] + (hk, grp) + g.shape[-2:])
        k, v = xp.expand_dims(k, -3), xp.expand_dims(v, -3)
    dv = matmul(xp.swapaxes(p, -1, -2), g)
    dp = matmul(g, xp.swapaxes(v, -1, -2))
    ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True))
    dq = matmul(ds, k) * scale
    dk = matmul(xp.swapaxes(ds, -1, -2), q) * scale
    dm = ds
    if hk:
        dq = dq.reshape(dq.shape[:-4] + (hk * grp,) + dq.shape[-2:])
        dk, dv = dk.sum(axis=-3), dv.sum(axis=-3)
        if mask is not None and mask.ndim >= 3:
            dm = ds.reshape(ds.shape[:-4] + (hk * grp,) + ds.shape[-2:]) if mask.shape[-3] == hk * grp \
                else ds.sum(axis=-3)
    return [dq, dk, dv, dm]


def _group_mask_t(mask: Tensor, hk: int, g: int) -> Tensor:
    from . import expand_dims

    if mask.shape[-3] == hk * g:
        return mask.reshape(mask.shape[:-3] + (hk, g) + mask.shape[-2:])
    return expand_dims(mask, -3)


class Attention(Function):
    """Fused scaled dot-product attention (see module docstring)."""

    @staticmethod
    def forward(ctx, q, k, v, *mask, scale, causal):
        if STATE.grad_enabled:  # keep the probabilities for a fast backward (no-op on the replay context)
            out, probs = attention_forward(q, k, v, mask[0] if mask else None, scale, causal, keep_probs=True)
            ctx.probs = probs
            return out
        return attention_forward(q, k, v, mask[0] if mask else None, scale, causal)

    @staticmethod
    def backward(ctx, g):
        from . import expand_dims, ones, tril, where

        q, k, v, *mask = ctx.inputs
        probs = getattr(ctx, "probs", None)
        if probs is not None and not STATE.grad_enabled and STATE.observer is None:
            # first-order backward outside tracing: reuse the saved probabilities
            ctx.probs = None
            m = mask[0] if mask else None
            dq, dk, dv, dm = _fast_backward(q.data, k.data, v.data, g.data, probs, ctx.attrs["scale"],
                                            None if m is None else m.data)
            grads = [_unb(dq, q.shape), _unb(dk, k.shape), _unb(dv, v.shape)]
            if m is not None:
                grads.append(_unb(dm, m.shape) if m.dtype != np.bool_ and m.requires_grad else None)
            return tuple(grads)
        mask = mask[0] if mask else None
        scale, causal = ctx.attrs["scale"], ctx.attrs["causal"]
        hk, grp = _grouped(q.data, k.data)
        qs, ks, vs, gs = q, k, v, g
        if hk:
            qs = q.reshape(q.shape[:-3] + (hk, grp) + q.shape[-2:])
            gs = g.reshape(g.shape[:-3] + (hk, grp) + g.shape[-2:])
            ks, vs = expand_dims(k, -3), expand_dims(v, -3)
        lq, lk = q.shape[-2], k.shape[-2]
        scores = (qs @ ks.swapaxes(-1, -2)) * scale
        neg = _neg(scores.dtype)
        if causal:
            allowed = tril(ones((lq, lk), dtype=np.bool_), lk - lq)
            scores = where(allowed, scores, neg)
        mask_t = None
        if mask is not None:
            mask_t = mask
            if hk and mask.ndim >= 3:
                mask_t = _group_mask_t(mask, hk, grp)
            scores = where(mask_t, scores, neg) if mask.dtype == np.bool_ else scores + mask_t
        p = scores.softmax(-1)
        dv = p.swapaxes(-1, -2) @ gs
        dp = gs @ vs.swapaxes(-1, -2)
        ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True))
        dq = (ds @ ks) * scale
        dk = (ds.swapaxes(-1, -2) @ qs) * scale
        if hk:
            dq = dq.reshape(q.shape)
            dk = dk.sum(axis=-3)
            dv = dv.sum(axis=-3)
        grads = [unbroadcast(dq, q.shape), unbroadcast(dk, k.shape), unbroadcast(dv, v.shape)]
        if mask is not None:
            if mask.dtype != np.bool_ and mask.requires_grad:
                dm = ds
                if hk and mask.ndim >= 3:
                    dm = ds.reshape(ds.shape[:-4] + (hk * grp,) + ds.shape[-2:]) if mask.shape[-3] == hk * grp \
                        else ds.sum(axis=-3)
                grads.append(unbroadcast(dm, mask.shape))
            else:
                grads.append(None)
        return tuple(grads)


def attention(q: Tensor, k: Tensor, v: Tensor, mask: Any = None, scale: float = 1.0, causal: bool = False) -> Tensor:
    if mask is None:
        return Attention.apply(q, k, v, scale=float(scale), causal=bool(causal))
    return Attention.apply(q, k, v, mask, scale=float(scale), causal=bool(causal))
