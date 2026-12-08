"""Fused normalisation primitives: LayerNorm and RMSNorm as single ops.

``F.layer_norm`` and ``F.rms_norm`` (and so every ``nn.LayerNorm`` / ``nn.RMSNorm``) run these
instead of a chain of mean / variance / arithmetic ops. One op instead of eight means less
per-op overhead in eager training and decoding, and fewer temporaries.

Both are ordinary differentiable :class:`~axyvora._tensor.Function` s: the general backward is
written in tensor ops (so second derivatives, ``jit`` traces of training steps and ``vmap`` work as
before), and when only a first-order gradient is needed outside tracing, a fast path computes it
in array code from the per-row statistics the forward pass kept. The op names (``FusedLayerNorm``,
``FusedRMSNorm``) are the ones the graph compiler has always produced, so exported graphs and
``.axm`` files that contain them load everywhere.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._tensor import Function, _make
from ._helpers import first_order_backward, unbroadcast, xp_of

__all__ = ["FusedLayerNorm", "FusedRMSNorm"]


def _axes(axis: Any, ndim: int) -> tuple:
    axis = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
    return tuple(int(a) % ndim for a in axis)


def _sum_to(arr: Any, shape: tuple) -> Any:
    """Reverse broadcasting in array code (affine-parameter gradients)."""
    nd = arr.ndim - len(shape)
    axes = tuple(range(nd)) + tuple(i + nd for i, s in enumerate(shape) if s == 1 and arr.shape[i + nd] != 1)
    if axes:
        arr = arr.sum(axis=axes, keepdims=True)
    return arr.reshape(shape)


class FusedLayerNorm(Function):
    """``(x - mean) / sqrt(var + eps) [* gamma] [+ beta]`` over ``axis`` (biased variance)."""

    @staticmethod
    def forward(ctx, x, *affine, axis, eps, has_gamma, has_beta):
        xp = xp_of(x)
        ax = _axes(axis, x.ndim)
        mean = x.mean(axis=ax, keepdims=True)
        xc = x - mean
        var = xp.square(xc).mean(axis=ax, keepdims=True)
        var += eps
        rstd = xp.sqrt(var, out=var)
        xp.reciprocal(rstd, out=rstd)
        xc *= rstd
        if getattr(ctx, "requires_grad", False):  # per-row statistics for the fast backward (small)
            ctx.save_for_backward(mean, rstd)
        i = 0
        if has_gamma:
            xc *= affine[i]
            i += 1
        if has_beta:
            xc += affine[i]
        return xc

    @staticmethod
    def backward(ctx, g):
        a = ctx.attrs
        saved = ctx.__dict__.get("saved")
        if saved and first_order_backward():
            return _layer_norm_grads(ctx, g, saved)
        x, *affine = ctx.inputs
        ax = _axes(a["axis"], x.ndim)
        mu = x.mean(axis=ax, keepdims=True)
        xc = x - mu
        rstd = ((xc * xc).mean(axis=ax, keepdims=True) + a["eps"]).sqrt().reciprocal()
        xhat = xc * rstd
        i = 0
        grads = []
        dxhat = g
        if a["has_gamma"]:
            gamma = affine[i]
            dxhat = g * gamma
            i += 1
        dx = rstd * (dxhat - dxhat.mean(axis=ax, keepdims=True)
                     - xhat * (dxhat * xhat).mean(axis=ax, keepdims=True))
        grads.append(dx)
        if a["has_gamma"]:
            grads.append(unbroadcast(g * xhat, affine[0].shape))
        if a["has_beta"]:
            grads.append(unbroadcast(g, affine[-1].shape))
        return tuple(grads)


def _layer_norm_grads(ctx: Any, g: Any, saved: tuple) -> tuple:
    x, *affine = ctx.inputs  # (checks that x was not modified in place since forward)
    a = ctx.attrs
    mean, rstd = saved
    gd = g.data
    xd = x.data
    ax = _axes(a["axis"], xd.ndim)
    xhat = xd - mean
    xhat *= rstd
    grads: list = []
    want_x = x.requires_grad
    dxhat = gd * affine[0].data if a["has_gamma"] else gd
    if want_x:
        m1 = dxhat.mean(axis=ax, keepdims=True)
        m2 = (dxhat * xhat).mean(axis=ax, keepdims=True)
        dx = xhat * m2
        dx += m1
        xp_of(xd).subtract(dxhat, dx, out=dx)
        dx *= rstd
        grads.append(_make(dx))
    else:
        grads.append(None)
    i = 0
    if a["has_gamma"]:
        w = affine[0]
        grads.append(_make(_sum_to(gd * xhat, w.shape)) if w.requires_grad else None)
        i += 1
    if a["has_beta"]:
        b = affine[i]
        grads.append(_make(_sum_to(gd, b.shape)) if b.requires_grad else None)
    return tuple(grads)


class FusedRMSNorm(Function):
    """``x / sqrt(mean(x^2) + eps) [* weight]`` over ``axis``."""

    @staticmethod
    def forward(ctx, x, *w, axis, eps):
        xp = xp_of(x)
        ax = _axes(axis, x.ndim)
        ms = xp.square(x).mean(axis=ax, keepdims=True)
        ms += eps
        r = xp.sqrt(ms, out=ms)
        xp.reciprocal(r, out=r)
        out = x * r
        if getattr(ctx, "requires_grad", False):
            ctx.save_for_backward(r)
        if w:
            out *= w[0]
        return out

    @staticmethod
    def backward(ctx, g):
        saved = ctx.__dict__.get("saved")
        if saved and first_order_backward():
            return _rms_norm_grads(ctx, g, saved[0])
        x, *w = ctx.inputs
        ax = _axes(ctx.attrs["axis"], x.ndim)
        r = ((x * x).mean(axis=ax, keepdims=True) + ctx.attrs["eps"]).sqrt().reciprocal()
        xh = x * r
        dxh = g * w[0] if w else g
        dx = r * (dxh - xh * (dxh * xh).mean(axis=ax, keepdims=True))
        return (dx, unbroadcast(g * xh, w[0].shape)) if w else (dx,)


def _rms_norm_grads(ctx: Any, g: Any, r: Any) -> tuple:
    x, *w = ctx.inputs
    xd, gd = x.data, g.data
    ax = _axes(ctx.attrs["axis"], xd.ndim)
    xh = xd * r
    dxh = gd * w[0].data if w else gd
    dx = None
    if x.requires_grad:
        m = (dxh * xh).mean(axis=ax, keepdims=True)
        dx = xh * m
        xp_of(xd).subtract(dxh, dx, out=dx)
        dx *= r
        dx = _make(dx)
    if not w:
        return (dx,)
    return dx, (_make(_sum_to(gd * xh, w[0].shape)) if w[0].requires_grad else None)
