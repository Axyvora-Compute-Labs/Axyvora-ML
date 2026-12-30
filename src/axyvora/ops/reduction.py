"""Reduction primitives."""

from __future__ import annotations

from .._tensor import Function
from ._helpers import keepdims_shape, reduced_count, wide, xp_of


def _expand_grad(g, x_shape, axis, keepdims):
    if not keepdims:
        g = g.reshape(keepdims_shape(x_shape, axis))
    return g


class Sum(Function):
    @staticmethod
    def forward(ctx, x, axis, keepdims):
        return x.sum(axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        a = ctx.attrs
        g = _expand_grad(g, x.shape, a["axis"], a["keepdims"])
        return (g.broadcast_to(x.shape),)


class Mean(Function):
    @staticmethod
    def forward(ctx, x, axis, keepdims):
        return x.mean(axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        a = ctx.attrs
        g = _expand_grad(g, x.shape, a["axis"], a["keepdims"])
        n = reduced_count(x.shape, a["axis"])
        return (g.broadcast_to(x.shape) * (1.0 / max(n, 1)),)


class Var(Function):
    @staticmethod
    def forward(ctx, x, axis, keepdims, ddof):
        return x.var(axis=axis, keepdims=keepdims, ddof=ddof)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        a = ctx.attrs
        g = _expand_grad(g, x.shape, a["axis"], a["keepdims"])
        n = reduced_count(x.shape, a["axis"])
        mu = x.mean(axis=a["axis"], keepdims=True)
        return (g * (x - mu) * (2.0 / max(n - a["ddof"], 1)),)


class Max(Function):
    @staticmethod
    def forward(ctx, x, axis, keepdims):
        return x.max(axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(ctx, g):
        return (_minmax_backward(ctx, g),)


class Min(Function):
    @staticmethod
    def forward(ctx, x, axis, keepdims):
        return x.min(axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(ctx, g):
        return (_minmax_backward(ctx, g),)


def _minmax_backward(ctx, g):
    (x,) = ctx.inputs
    a = ctx.attrs
    out = _expand_grad(ctx.output, x.shape, a["axis"], a["keepdims"])
    g = _expand_grad(g, x.shape, a["axis"], a["keepdims"])
    mask = (x == out).astype(g.dtype)
    count = mask.sum(axis=a["axis"], keepdims=True)
    return g * mask / count


class Prod(Function):
    """Product reduction. The gradient uses ``out / x`` and is undefined at zeros."""

    @staticmethod
    def forward(ctx, x, axis, keepdims):
        return x.prod(axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        a = ctx.attrs
        out = _expand_grad(ctx.output, x.shape, a["axis"], a["keepdims"])
        g = _expand_grad(g, x.shape, a["axis"], a["keepdims"])
        return (g * out / x,)


class LogSumExp(Function):
    @staticmethod
    def forward(ctx, x, axis, keepdims):
        xp, h = xp_of(x), wide(x)
        m = h.max(axis=axis, keepdims=True)
        m = xp.where(xp.isfinite(m), m, 0)
        out = (xp.log(xp.exp(h - m).sum(axis=axis, keepdims=True)) + m).astype(x.dtype, copy=False)
        if not keepdims:
            out = out.reshape([s for i, s in enumerate(out.shape) if axis is not None and i not in axis]
                              if axis is not None else ())
        return out

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        a = ctx.attrs
        out = _expand_grad(ctx.output, x.shape, a["axis"], a["keepdims"])
        g = _expand_grad(g, x.shape, a["axis"], a["keepdims"])
        return (g * (x - out).exp(),)


class Cumsum(Function):
    @staticmethod
    def forward(ctx, x, axis):
        return xp_of(x).cumsum(x, axis=axis)

    @staticmethod
    def backward(ctx, g):
        axis = ctx.attrs["axis"]
        return (g.flip(axis).cumsum(axis).flip(axis),)


class ArgMax(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x, axis, keepdims):
        return xp_of(x).argmax(x, axis=axis, keepdims=keepdims)


class ArgMin(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x, axis, keepdims):
        return xp_of(x).argmin(x, axis=axis, keepdims=keepdims)


class ArgSort(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x, axis, descending):
        xp = xp_of(x)
        idx = xp.argsort(x, axis=axis, kind="stable")
        if descending:
            idx = xp.flip(idx, axis=axis)
        return idx


class Any(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x, axis, keepdims):
        return x.any(axis=axis, keepdims=keepdims)


class All(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x, axis, keepdims):
        return x.all(axis=axis, keepdims=keepdims)
