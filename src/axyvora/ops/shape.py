"""Shape-manipulation primitives.

Shape-dependent values are computed from the *runtime* input shapes inside
``forward`` wherever possible, so graphs exported with dynamic dimensions keep
working for new sizes.
"""

from __future__ import annotations

import numpy as np

from .._tensor import Function
from ._helpers import unbroadcast, xp_of


class Reshape(Function):
    @staticmethod
    def forward(ctx, x, shape):
        return x.reshape(shape)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (Reshape.apply(g, shape=x.shape),)


class Transpose(Function):
    @staticmethod
    def forward(ctx, x, axes):
        return x.transpose(axes)

    @staticmethod
    def backward(ctx, g):
        inv = tuple(int(i) for i in np.argsort(ctx.attrs["axes"]))
        return (Transpose.apply(g, axes=inv),)


class BroadcastTo(Function):
    @staticmethod
    def forward(ctx, x, shape):
        return xp_of(x).broadcast_to(x, shape)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (unbroadcast(g, x.shape),)


class ExpandDims(Function):
    @staticmethod
    def forward(ctx, x, axis):
        return xp_of(x).expand_dims(x, axis)

    @staticmethod
    def backward(ctx, g):
        return (Squeeze.apply(g, axis=(ctx.attrs["axis"],)),)


class Squeeze(Function):
    @staticmethod
    def forward(ctx, x, axis):
        return xp_of(x).squeeze(x, axis=axis)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (Reshape.apply(g, shape=x.shape),)


class Flatten(Function):
    @staticmethod
    def forward(ctx, x, start_dim, end_dim):
        nd = x.ndim
        if nd == 0:
            return x.reshape(1)
        s, e = start_dim % nd, end_dim % nd
        return x.reshape(x.shape[:s] + (-1,) + x.shape[e + 1:])

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (Reshape.apply(g, shape=x.shape),)


class Unflatten(Function):
    @staticmethod
    def forward(ctx, x, dim, sizes):
        d = dim % x.ndim
        return x.reshape(x.shape[:d] + tuple(sizes) + x.shape[d + 1:])

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (Reshape.apply(g, shape=x.shape),)


class Concatenate(Function):
    @staticmethod
    def forward(ctx, *xs, axis):
        return xp_of(xs[0]).concatenate(xs, axis=axis)

    @staticmethod
    def backward(ctx, g):
        axis = ctx.attrs["axis"]
        grads = []
        start = 0
        for p in ctx.parents:
            size = p.shape[axis]
            if p.requires_grad:
                index = (slice(None),) * axis + (slice(start, start + size),)
                grads.append(g[index])
            else:
                grads.append(None)
            start += size
        return tuple(grads)


class Pad(Function):
    @staticmethod
    def forward(ctx, x, pad_width, value):
        return xp_of(x).pad(x, pad_width, mode="constant", constant_values=value)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        index = tuple(slice(before, before + s) for (before, _), s in zip(ctx.attrs["pad_width"], x.shape))
        return (g[index],)


class Flip(Function):
    @staticmethod
    def forward(ctx, x, axis):
        return xp_of(x).flip(x, axis=axis)

    @staticmethod
    def backward(ctx, g):
        return (Flip.apply(g, axis=ctx.attrs["axis"]),)


class Tile(Function):
    @staticmethod
    def forward(ctx, x, reps):
        return xp_of(x).tile(x, reps)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        reps = tuple(ctx.attrs["reps"])
        nd = max(len(reps), x.ndim)
        reps = (1,) * (nd - len(reps)) + reps
        xs = (1,) * (nd - x.ndim) + tuple(x.shape)
        inter = []
        for r, s in zip(reps, xs):
            inter += [r, s]
        gr = g.reshape(tuple(inter)).sum(axis=tuple(range(0, 2 * nd, 2)))
        return (gr.reshape(x.shape),)


class Repeat(Function):
    """``np.repeat`` with an integer repeat count."""

    @staticmethod
    def forward(ctx, x, repeats, axis):
        return xp_of(x).repeat(x, repeats, axis=axis)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        r, axis = ctx.attrs["repeats"], ctx.attrs["axis"]
        if axis is None:
            return (g.reshape((x.numel(), r)).sum(axis=1).reshape(x.shape),)
        shape = x.shape[:axis] + (x.shape[axis], r) + x.shape[axis + 1:]
        return (g.reshape(shape).sum(axis=axis + 1),)


class Tril(Function):
    @staticmethod
    def forward(ctx, x, k):
        return xp_of(x).tril(x, k)

    @staticmethod
    def backward(ctx, g):
        return (Tril.apply(g, k=ctx.attrs["k"]),)


class Triu(Function):
    @staticmethod
    def forward(ctx, x, k):
        return xp_of(x).triu(x, k)

    @staticmethod
    def backward(ctx, g):
        return (Triu.apply(g, k=ctx.attrs["k"]),)
