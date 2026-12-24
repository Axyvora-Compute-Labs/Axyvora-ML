"""Linear-algebra primitives."""

from __future__ import annotations

import math

from .._tensor import Function
from ._helpers import einsum, matmul, unbroadcast, xp_of


class MatMul(Function):
    @staticmethod
    def forward(ctx, a, b):
        return matmul(a, b)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.inputs
        ga = gb = None
        if a.ndim == 1 and b.ndim == 1:
            if a.requires_grad:
                ga = g * b
            if b.requires_grad:
                gb = g * a
            return ga, gb
        a2 = a.expand_dims(0) if a.ndim == 1 else a
        b2 = b.expand_dims(-1) if b.ndim == 1 else b
        g2 = g
        if a.ndim == 1:
            g2 = g2.expand_dims(-2)
        if b.ndim == 1:
            g2 = g2.expand_dims(-1)
        if a.requires_grad:
            ga = unbroadcast(MatMul.apply(g2, b2.mT), a2.shape)
            if a.ndim == 1:
                ga = ga.reshape(a.shape)
        if b.requires_grad:
            gb = unbroadcast(MatMul.apply(a2.mT, g2), b2.shape)
            if b.ndim == 1:
                gb = gb.reshape(b.shape)
        return ga, gb


class Linear(Function):
    """Fused ``x @ w.T (+ b)`` that runs as a single GEMM for any batch rank."""

    @staticmethod
    def forward(ctx, x, w, *b):
        if x.ndim > 2:
            out = matmul(x.reshape(math.prod(x.shape[:-1]), x.shape[-1]), w.T).reshape(x.shape[:-1] + (w.shape[0],))
        else:
            out = matmul(x, w.T)
        if b:
            out = out + b[0]
        return out

    @staticmethod
    def backward(ctx, g):
        x, w, *b = ctx.inputs
        gx = gw = gb = None
        if x.requires_grad:
            gx = MatMul.apply(g, w)
        if w.requires_grad:
            g2 = g.reshape((-1, w.shape[0]))
            x2 = x.reshape((-1, w.shape[1]))
            gw = MatMul.apply(g2.mT, x2)
        if b and b[0].requires_grad:
            gb = unbroadcast(g, b[0].shape)  # a bias may also be one value for all outputs
        return (gx, gw, gb) if b else (gx, gw)


class Einsum(Function):
    """``einsum`` with explicit output subscripts (``"ij,jk->ik"``)."""

    @staticmethod
    def forward(ctx, *xs, subscripts):
        return einsum(subscripts, *xs)

    @staticmethod
    def backward(ctx, g):
        ins, out_sub = ctx.attrs["subscripts"].split("->")
        in_subs = ins.split(",")
        ops = ctx.inputs
        grads = []
        for k, (sub_k, op_k) in enumerate(zip(in_subs, ops)):
            if not op_k.requires_grad:
                grads.append(None)
                continue
            if len(set(sub_k)) != len(sub_k):
                raise NotImplementedError("einsum gradient with repeated indices in one operand")
            other_subs = [out_sub] + [s for j, s in enumerate(in_subs) if j != k]
            others = [g] + [o for j, o in enumerate(ops) if j != k]
            avail = set("".join(other_subs))
            target = "".join(c for c in sub_k if c in avail)
            gk = Einsum.apply(*others, subscripts=",".join(other_subs) + "->" + target)
            # letters only present in this operand were summed: broadcast them back
            for pos, c in enumerate(sub_k):
                if c not in avail:
                    gk = gk.expand_dims(pos)
            if gk.shape != op_k.shape:
                gk = gk.broadcast_to(op_k.shape) if all(
                    s1 in (1, s2) for s1, s2 in zip(gk.shape, op_k.shape)) else unbroadcast(gk, op_k.shape)
            grads.append(gk)
        return tuple(grads)


class Inv(Function):
    @staticmethod
    def forward(ctx, a):
        return xp_of(a).linalg.inv(a)

    @staticmethod
    def backward(ctx, g):
        inv_t = ctx.output.mT
        return (-(inv_t @ g @ inv_t),)


class Det(Function):
    @staticmethod
    def forward(ctx, a):
        return xp_of(a).linalg.det(a)

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.inputs
        scale = (g * ctx.output).expand_dims(-1).expand_dims(-1)
        return (scale * Inv.apply(a).mT,)


class Solve(Function):
    """Solve ``a @ x = b`` for ``b`` with shape ``(..., n, k)``."""

    @staticmethod
    def forward(ctx, a, b):
        return xp_of(a).linalg.solve(a, b)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.inputs
        gb = Solve.apply(a.mT, g)
        ga = -(gb @ ctx.output.mT) if a.requires_grad else None
        return (unbroadcast(ga, a.shape) if ga is not None else None,
                unbroadcast(gb, b.shape) if b.requires_grad else None)
