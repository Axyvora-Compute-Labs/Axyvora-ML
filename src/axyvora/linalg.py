"""Linear algebra (``ax.linalg``).

``inv``, ``det``, ``slogdet``, ``solve``, ``norm``, ``matrix_power`` and
``cholesky`` are differentiable.  Decompositions marked *eager* (``svd``,
``qr``, ``eigh``, ``eigvalsh``, ``pinv``, ``lstsq``) run on concrete values and return
constants (no gradient, not traceable).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from . import ops as _ops
from ._tensor import Function, Tensor, _make
from .ops import linalg as _L
from .ops._helpers import to_tensor

__all__ = [
    "inv", "det", "slogdet", "solve", "norm", "vector_norm", "matrix_norm", "matrix_power",
    "cholesky", "svd", "qr", "eigh", "eigvalsh", "pinv", "lstsq", "matrix_rank",
]


def inv(a: Any) -> Tensor:
    return _L.Inv.apply(to_tensor(a))


def det(a: Any) -> Tensor:
    return _L.Det.apply(to_tensor(a))


def slogdet(a: Any) -> tuple[Tensor, Tensor]:
    """``(sign, log|det|)``; the log-determinant is differentiable."""
    a = to_tensor(a)
    d = det(a)
    return _ops.sign(d).detach(), _ops.log(_ops.abs(d))


def solve(a: Any, b: Any) -> Tensor:
    a, b = to_tensor(a), to_tensor(b)
    if b.ndim == 1:
        return _L.Solve.apply(a, b.expand_dims(-1)).squeeze(-1)
    return _L.Solve.apply(a, b)


def norm(x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False) -> Tensor:  # noqa: A002
    return _ops.norm(x, ord, axis, keepdims)


vector_norm = norm


def matrix_norm(x: Any, ord: Any = "fro", keepdims: bool = False) -> Tensor:  # noqa: A002
    if ord != "fro":
        raise NotImplementedError("only the Frobenius matrix norm is differentiable here")
    return _ops.norm(x, None, axis=(-2, -1), keepdims=keepdims)


def matrix_power(a: Any, n: int) -> Tensor:
    a = to_tensor(a)
    if n < 0:
        a, n = inv(a), -n
    result = None
    base = a
    while n:
        if n & 1:
            result = base if result is None else result @ base
        n >>= 1
        if n:
            base = base @ base
    if result is None:
        eye = _ops.eye(a.shape[-1], dtype=a.dtype)
        return _ops.broadcast_to(eye, a.shape)
    return result


def cholesky(a: Any) -> Tensor:
    """Lower Cholesky factor, differentiable via the standard symmetric formula."""
    return _Cholesky.apply(to_tensor(a))


class _Cholesky(Function):
    op_name = "Cholesky"

    @staticmethod
    def forward(ctx, a):
        return np.linalg.cholesky(a)

    @staticmethod
    def backward(ctx, g):
        # Murray (2016): A_bar = 0.5 * L^-T Phi(L^T G) L^-1, symmetrised
        L = ctx.output
        P = L.mT @ g
        P = _ops.tril(P) - 0.5 * (P * _ops.eye(P.shape[-1], dtype=P.dtype))
        Linv = inv(L)
        S = Linv.mT @ P @ Linv
        return (0.5 * (S + S.mT),)


def _eager(x: Any) -> np.ndarray:
    return to_tensor(x).numpy()


def svd(a: Any, full_matrices: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    u, s, vh = np.linalg.svd(_eager(a), full_matrices=full_matrices)
    return _make(u), _make(s), _make(vh)


def qr(a: Any) -> tuple[Tensor, Tensor]:
    q, r = np.linalg.qr(_eager(a))
    return _make(q), _make(r)


def eigh(a: Any) -> tuple[Tensor, Tensor]:
    w, v = np.linalg.eigh(_eager(a))
    return _make(w), _make(v)


def eigvalsh(a: Any) -> Tensor:
    return _make(np.linalg.eigvalsh(_eager(a)))


def pinv(a: Any, rcond: float = 1e-15) -> Tensor:
    return _make(np.linalg.pinv(_eager(a), rcond=rcond))


def lstsq(a: Any, b: Any, rcond: Optional[float] = None) -> Tensor:
    return _make(np.linalg.lstsq(_eager(a), _eager(b), rcond=rcond)[0])


def matrix_rank(a: Any, tol: Optional[float] = None) -> int:
    return int(np.linalg.matrix_rank(_eager(a), tol=tol))
