"""Fused primitives produced by the graph compiler.

Each is an ordinary :class:`~axyvora._tensor.Function` (so graphs that contain
them run in every executor, and their backward passes are differentiable), but
the forward pass does in one or two array operations what the unfused graph did
in many, allocating fewer temporaries.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._tensor import Function
from ..ops._helpers import unbroadcast, xp_of

__all__ = ["FusedLayerNorm", "FusedRMSNorm", "FusedElementwise", "UFUNC_OPS"]


def _into(ufunc: Any, buf: Any, other: Any) -> Any:
    """``ufunc(buf, other)``, written into ``buf`` (which must be ours) when the result has its shape and dtype."""
    same = np.result_type(buf, other) == buf.dtype and np.broadcast_shapes(buf.shape, other.shape) == buf.shape
    return ufunc(buf, other, out=buf) if same else ufunc(buf, other)


def _axes(axis: Any, ndim: int) -> tuple:
    axis = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
    return tuple(int(a) % ndim for a in axis)


class FusedLayerNorm(Function):
    """``(x - mean) / sqrt(var + eps) [* gamma] [+ beta]`` over ``axis``."""

    @staticmethod
    def forward(ctx, x, *affine, axis, eps, has_gamma, has_beta):
        ax = _axes(axis, x.ndim)
        xc = x - x.mean(axis=ax, keepdims=True)
        var = (xc * xc).mean(axis=ax, keepdims=True)
        xc *= 1.0 / xp_of(x).sqrt(var + eps)
        i = 0
        if has_gamma:
            xc = _into(xp_of(x).multiply, xc, affine[i])
            i += 1
        if has_beta:
            xc = _into(xp_of(x).add, xc, affine[i])
        return xc

    @staticmethod
    def backward(ctx, g):
        x, *affine = ctx.inputs
        a = ctx.attrs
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


class FusedRMSNorm(Function):
    """``x / sqrt(mean(x^2) + eps) [* weight]`` over ``axis``."""

    @staticmethod
    def forward(ctx, x, *w, axis, eps):
        xp = xp_of(x)
        ax = _axes(axis, x.ndim)
        out = x * (1.0 / xp.sqrt((x * x).mean(axis=ax, keepdims=True) + eps))
        return _into(xp.multiply, out, w[0]) if w else out

    @staticmethod
    def backward(ctx, g):
        x, *w = ctx.inputs
        ax = _axes(ctx.attrs["axis"], x.ndim)
        r = ((x * x).mean(axis=ax, keepdims=True) + ctx.attrs["eps"]).sqrt().reciprocal()
        xh = x * r
        dxh = g * w[0] if w else g
        dx = r * (dxh - xh * (dxh * xh).mean(axis=ax, keepdims=True))
        return (dx, unbroadcast(g * xh, w[0].shape)) if w else (dx,)


# op name -> (ufunc name, number of tensor operands); these run in place in a reused buffer
UFUNC_OPS = {
    "Add": ("add", 2), "Sub": ("subtract", 2), "Mul": ("multiply", 2), "Div": ("divide", 2),
    "Maximum": ("maximum", 2), "Minimum": ("minimum", 2), "Neg": ("negative", 1), "Exp": ("exp", 1),
    "Log": ("log", 1), "Sqrt": ("sqrt", 1), "Reciprocal": ("reciprocal", 1), "Tanh": ("tanh", 1),
    "Abs": ("absolute", 1), "Sin": ("sin", 1), "Cos": ("cos", 1),
}


class FusedElementwise(Function):
    """A chain of element-wise ops executed with one reused output buffer.

    ``program`` is a tuple of ``(op, attrs, args)`` steps where each arg is
    ``("i", k)`` (the k-th input) or ``("s", j)`` (the result of step j). The
    last step is the result. Steps whose op has a NumPy ufunc run in place into
    the buffer when shapes and dtypes allow; other ops call their own kernel.
    """

    differentiable = False  # produced only by the inference compiler

    @staticmethod
    def forward(ctx, *inputs, program):
        from ..jit.graph import NULL_CTX, resolve_function

        xp = xp_of(inputs[0])
        if xp is not np:  # GPU: one generated CUDA kernel for the whole chain when possible
            from .codegen import cuda_kernel

            kernel = cuda_kernel(program, [x.dtype for x in inputs])
            if kernel is not None:
                return kernel(*inputs)
        vals: list = []
        owned: list = []  # whether vals[j] is a buffer this kernel allocated (safe to overwrite)
        last_use = {}
        for j, (_, _, args) in enumerate(program):
            for kind, k in args:
                if kind == "s":
                    last_use[k] = j
        for j, (op, attrs, args) in enumerate(program):
            operands = [inputs[k] if kind == "i" else vals[k] for kind, k in args]
            floating = all(o.dtype.kind == "f" for o in operands)  # else a ufunc may differ from the op or its dtype
            uf = UFUNC_OPS.get(op) if floating else None
            if uf is not None and len(operands) == uf[1]:
                fn = getattr(xp, uf[0])
                out = None
                for (kind, k), v in zip(args, operands):
                    if kind == "s" and owned[k] and last_use.get(k) == j:
                        shape = np.broadcast_shapes(*[np.shape(o) for o in operands])
                        dtype = np.result_type(*operands)
                        if v.shape == shape and v.dtype == dtype:
                            out = v
                            break
                res = fn(*operands, out=out) if out is not None else fn(*operands)
                vals.append(res)
                owned.append(isinstance(res, xp.ndarray))  # 0-d ufunc results are scalars
            elif op == "Relu" and floating:
                v, (kind, k) = operands[0], args[0]
                inplace = kind == "s" and owned[k] and last_use.get(k) == j
                res = xp.maximum(v, 0, out=v) if inplace else xp.maximum(v, 0).astype(v.dtype, copy=False)
                vals.append(res)
                owned.append(isinstance(res, xp.ndarray))
            else:  # other kernels may return views of their inputs: never write into their results
                vals.append(resolve_function(op).forward(NULL_CTX, *operands, **dict(attrs)))
                owned.append(False)
        return vals[-1]
