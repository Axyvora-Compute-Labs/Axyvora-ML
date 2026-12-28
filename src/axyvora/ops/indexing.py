"""Indexing primitives: getitem, gather/scatter and functional index updates."""

from __future__ import annotations

from .._tensor import Function
from ._helpers import check_rows, decode_index, unbroadcast, xp_of


class GetItem(Function):
    """``x[index]``; tensor indices are extra (non-differentiable) inputs.

    ``lookup=True`` marks the row lookup of an embedding, whose ids must not be negative."""

    @staticmethod
    def forward(ctx, x, *idx, spec, lookup=False):
        if lookup:
            check_rows(idx[0], x.shape[[s[0] for s in spec].index("t")])
        return x[decode_index(spec, idx)]

    @staticmethod
    def backward(ctx, g):
        x, *idx = ctx.parents
        gx = GetItemBackward.apply(g, *idx, spec=ctx.attrs["spec"], shape=x.shape)
        return (gx,) + (None,) * len(idx)


class GetItemBackward(Function):
    """Scatter-add ``g`` into a zero tensor of ``shape`` at ``index``."""

    @staticmethod
    def forward(ctx, g, *idx, spec, shape):
        xp = xp_of(g)
        out = xp.zeros(shape, dtype=g.dtype)
        index = decode_index(spec, idx, expand_bool=True)
        if idx:
            xp.add.at(out, index, g)
        else:
            out[index] = g
        return out

    @staticmethod
    def backward(ctx, gg):
        _, *idx = ctx.parents
        return (GetItem.apply(gg, *idx, spec=ctx.attrs["spec"]),) + (None,) * len(idx)


class TakeAlongAxis(Function):
    @staticmethod
    def forward(ctx, x, idx, axis):
        return xp_of(x).take_along_axis(x, idx, axis=axis)

    @staticmethod
    def backward(ctx, g):
        x, idx = ctx.parents
        return ScatterAddAlongAxis.apply(g, idx, shape=x.shape, axis=ctx.attrs["axis"]), None


class ScatterAddAlongAxis(Function):
    @staticmethod
    def forward(ctx, g, idx, shape, axis):
        xp = xp_of(g)
        out = xp.zeros(shape, dtype=g.dtype)
        grid = list(xp.indices(g.shape, sparse=True))
        grid[axis] = xp.broadcast_to(idx, g.shape)
        xp.add.at(out, tuple(grid), g)
        return out

    @staticmethod
    def backward(ctx, gg):
        _, idx = ctx.parents
        return TakeAlongAxis.apply(gg, idx, axis=ctx.attrs["axis"]), None


class IndexUpdate(Function):
    """Functional ``x.at[index].set(v)`` / ``.add(v)``."""

    @staticmethod
    def forward(ctx, x, v, *idx, spec, mode):
        xp = xp_of(x)
        out = x.copy()
        index = decode_index(spec, idx, expand_bool=mode == "add")
        v = v.astype(x.dtype, copy=False)
        if mode == "set":
            out[index] = v
        else:
            xp.add.at(out, index, v)
        return out

    @staticmethod
    def backward(ctx, g):
        from . import scalar_like

        x, v, *idx = ctx.parents
        spec, mode = ctx.attrs["spec"], ctx.attrs["mode"]
        gx = gv = None
        if x.requires_grad:
            gx = g if mode == "add" else IndexUpdate.apply(g, scalar_like(0, g), *idx, spec=spec, mode="set")
        if v.requires_grad:
            gv = unbroadcast(GetItem.apply(g, *idx, spec=spec), v.shape)
        return (gx, gv) + (None,) * len(idx)
