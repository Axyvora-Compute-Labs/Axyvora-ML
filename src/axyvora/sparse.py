"""Sparse tensors: COO and CSR layouts with differentiable sparse-dense products.

::

    import axyvora as ax

    A = ax.sparse.coo_tensor(indices, values, shape=(n, n))    # indices: (2, nnz) int
    y = A @ x                                  # sparse x dense -> dense; gradients flow to A.values and x
    A.to_dense(), A.to_csr(), A.T, A * 2.0, A + B
    ax.sparse.from_dense(x), ax.sparse.eye(n), ax.sparse.sum(A, axis=1)

Only the non-zero entries (``values``, a regular :class:`~axyvora.Tensor`) can carry gradients;
the sparsity pattern (``indices``) is fixed. The product ``A @ X`` is one primitive (``SpMM``)
whose backward pass is written with differentiable ops, so higher-order gradients work.

The forward pass uses ``scipy.sparse`` when SciPy is installed, and otherwise a pure-NumPy
segmented reduction (rows sorted once, then ``np.add.reduceat``). 2-D tensors only.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np

from . import ops as _ops
from ._tensor import Function, Tensor, _make

__all__ = ["SparseTensor", "coo_tensor", "csr_tensor", "from_dense", "eye", "mm", "sum", "is_sparse",
           "spmm_available_backend"]



def _scipy_sparse() -> Any:
    """``scipy.sparse`` (the optional fast path), or None without SciPy.

    Imported on first use, not with this module: it takes 0.1-0.2 s. Setting the module attribute
    ``_sp`` (for example to None, to force the NumPy path) takes precedence.
    """
    g = globals()
    if "_sp" not in g:
        try:
            import scipy.sparse as sp
        except ImportError:  # pragma: no cover - SciPy is optional
            sp = None
        g["_sp"] = sp
    return g["_sp"]


def __getattr__(name: str) -> Any:  # PEP 562: ``axyvora.sparse._sp`` loads SciPy when it is first read
    if name == "_sp":
        return _scipy_sparse()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def spmm_available_backend() -> str:
    return "scipy" if _scipy_sparse() is not None else "numpy"


def _spmm_array(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, dense: np.ndarray, n_rows: int) -> np.ndarray:
    """``A @ dense`` for COO ``A`` with sorted ``rows`` (any dtype combination NumPy accepts)."""
    squeeze = dense.ndim == 1
    d2 = dense[:, None] if squeeze else dense
    dtype = np.result_type(vals.dtype, d2.dtype)
    if rows.size == 0:
        out = np.zeros((n_rows, d2.shape[1]), dtype=dtype)
    elif d2.ndim == 2 and _scipy_sparse() is not None:
        a = _scipy_sparse().csr_matrix((vals.astype(dtype, copy=False), (rows, cols)), shape=(n_rows, d2.shape[0]))
        out = np.asarray(a @ d2.astype(dtype, copy=False))
    else:
        prod = vals.astype(dtype, copy=False)[:, None] * d2[cols]
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        out = np.zeros((n_rows, d2.shape[1]), dtype=dtype)
        out[rows[starts]] = np.add.reduceat(prod, starts, axis=0)
    return out[:, 0] if squeeze else out


class SpMM(Function):
    """``out[r] += values[e] * dense[c]`` for every non-zero ``e = (r, c)``; inputs: rows, cols, values, dense."""

    op_name = "SpMM"

    @staticmethod
    def forward(ctx, rows, cols, values, dense, n_rows):
        if rows.size > 1 and _scipy_sparse() is None and np.any(rows[1:] < rows[:-1]):  # reduceat: sorted rows
            order = np.argsort(rows, kind="stable")
            rows, cols, values = rows[order], cols[order], values[order]
        return _spmm_array(rows, cols, values, dense, int(n_rows))

    @staticmethod
    def backward(ctx, g):
        rows, cols, values, dense = ctx.inputs
        d_values = d_dense = None
        need = ctx.needs_input_grad
        if need[2]:  # d values[e] = <g[r], dense[c]>
            gr, dc = g[rows], dense[cols]
            d_values = (gr * dc).sum(axis=-1) if g.ndim == 2 else gr * dc
        if need[3]:  # d dense = A^T g
            d_dense = SpMM.apply(cols, rows, values, g, n_rows=dense.shape[0])
        return None, None, d_values, d_dense


class SparseTensor:
    """A 2-D sparse matrix: COO ``indices`` (``(2, nnz)``) + differentiable ``values`` (``(nnz,)``).

    ``layout`` is ``"coo"`` or ``"csr"``; CSR keeps ``crow_indices`` (row pointers) as well, and
    its entries are sorted by row. Both behave the same in every operation.
    """

    __array_priority__ = 100  # make ``ndarray @ SparseTensor`` defer to __rmatmul__
    is_sparse_tensor = True

    def __init__(self, indices: Any, values: Any, shape: Sequence[int], layout: str = "coo",
                 coalesced: bool = False) -> None:
        idx = np.asarray(indices.numpy() if isinstance(indices, Tensor) else indices, dtype=np.int64)
        if idx.ndim != 2 or idx.shape[0] != 2:
            raise ValueError(f"indices must have shape (2, nnz), got {idx.shape}")
        self.values = values if isinstance(values, Tensor) else _make(np.asarray(values))
        if self.values.ndim != 1 or self.values.shape[0] != idx.shape[1]:
            raise ValueError(f"values must have shape ({idx.shape[1]},), got {self.values.shape}")
        self.shape = (int(shape[0]), int(shape[1]))
        if idx.size and (idx.min() < 0 or idx[0].max() >= self.shape[0] or idx[1].max() >= self.shape[1]):
            raise ValueError(f"indices out of range for shape {self.shape}")
        self.indices = idx
        self.layout = layout
        self.is_coalesced = coalesced

    # -- properties ------------------------------------------------------- #
    @property
    def nnz(self) -> int:
        return int(self.indices.shape[1])

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    @property
    def ndim(self) -> int:
        return 2

    @property
    def density(self) -> float:
        return self.nnz / max(1, self.shape[0] * self.shape[1])

    @property
    def rows(self) -> np.ndarray:
        return self.indices[0]

    @property
    def cols(self) -> np.ndarray:
        return self.indices[1]

    @property
    def crow_indices(self) -> np.ndarray:
        """CSR row pointers (``(rows + 1,)``); entries must be sorted by row (``to_csr()``)."""
        return np.r_[0, np.cumsum(np.bincount(self.rows, minlength=self.shape[0]))].astype(np.int64)

    @property
    def requires_grad(self) -> bool:
        return self.values.requires_grad

    def requires_grad_(self, flag: bool = True) -> "SparseTensor":
        self.values.requires_grad_(flag)
        return self

    def __repr__(self) -> str:
        return f"SparseTensor(shape={self.shape}, nnz={self.nnz}, layout={self.layout}, dtype={self.dtype})"

    # -- conversions ------------------------------------------------------ #
    def to_dense(self) -> Tensor:
        """Dense copy; differentiable with respect to ``values``."""
        flat = self.rows * self.shape[1] + self.cols
        z = _ops.zeros((self.shape[0] * self.shape[1],), dtype=self.values.dtype)
        dense = _ops.scatter_add(z, 0, _make(flat), self.values)
        return dense.reshape(self.shape)

    def numpy(self) -> np.ndarray:
        return self.to_dense().numpy()

    def coalesce(self) -> "SparseTensor":
        """Sort by (row, col) and sum duplicate entries (differentiable)."""
        if self.is_coalesced:
            return self
        key = self.rows * self.shape[1] + self.cols
        uniq, inverse = np.unique(key, return_inverse=True)
        if uniq.size == key.size:
            order = np.argsort(key, kind="stable")
            vals = self.values[_make(order)]
        else:
            z = _ops.zeros((uniq.size,), dtype=self.values.dtype)
            vals = _ops.scatter_add(z, 0, _make(inverse.reshape(-1)), self.values)
        idx = np.stack([uniq // self.shape[1], uniq % self.shape[1]])
        return SparseTensor(idx, vals, self.shape, self.layout, coalesced=True)

    def to_csr(self) -> "SparseTensor":
        out = self.coalesce()
        return SparseTensor(out.indices, out.values, out.shape, "csr", coalesced=True)

    def to_coo(self) -> "SparseTensor":
        return SparseTensor(self.indices, self.values, self.shape, "coo", self.is_coalesced)

    def to_scipy(self) -> Any:
        sp = _scipy_sparse()
        if sp is None:  # pragma: no cover - SciPy is optional
            raise ImportError("to_scipy needs SciPy (pip install scipy)")
        m = sp.coo_matrix((self.values.numpy(), (self.rows, self.cols)), shape=self.shape)
        return m.tocsr() if self.layout == "csr" else m

    # -- algebra ---------------------------------------------------------- #
    def with_values(self, values: Tensor) -> "SparseTensor":
        """Same sparsity pattern, new values (e.g. ``A.with_values(ax.exp(A.values))``)."""
        return SparseTensor(self.indices, values, self.shape, self.layout, self.is_coalesced)

    @property
    def T(self) -> "SparseTensor":  # noqa: N802
        return SparseTensor(self.indices[::-1].copy(), self.values, self.shape[::-1], "coo")

    def __matmul__(self, other: Any) -> Any:
        return mm(self, other)

    def __rmatmul__(self, other: Any) -> Tensor:  # dense @ sparse = (sparse^T @ dense^T)^T
        other = other if isinstance(other, Tensor) else _make(np.asarray(other))
        return mm(self.T, other.T).T

    def __mul__(self, other: Any) -> "SparseTensor":
        if isinstance(other, SparseTensor):
            raise TypeError("sparse * sparse is not supported; use to_dense() or multiply values directly")
        if isinstance(other, Tensor) and other.ndim > 0:
            raise TypeError("sparse * tensor supports scalars only")
        return self.with_values(self.values * other)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> "SparseTensor":
        return self.with_values(self.values / other)

    def __neg__(self) -> "SparseTensor":
        return self.with_values(-self.values)

    def __add__(self, other: Any) -> Any:
        if isinstance(other, SparseTensor):
            if other.shape != self.shape:
                raise ValueError(f"shape mismatch {self.shape} vs {other.shape}")
            idx = np.concatenate([self.indices, other.indices], axis=1)
            vals = _ops.concatenate([self.values, other.values.astype(self.values.dtype)], axis=0)
            return SparseTensor(idx, vals, self.shape).coalesce()
        return self.to_dense() + other

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        return self + (-other)


def coo_tensor(indices: Any, values: Any, shape: Sequence[int], requires_grad: bool = False) -> SparseTensor:
    """COO sparse matrix from ``indices`` (``(2, nnz)``) and ``values`` (``(nnz,)``)."""
    out = SparseTensor(indices, values, shape)
    if requires_grad:
        out.values.requires_grad_(True)
    return out


def csr_tensor(crow_indices: Any, col_indices: Any, values: Any, shape: Sequence[int],
               requires_grad: bool = False) -> SparseTensor:
    """CSR sparse matrix from row pointers, column indices and values (as ``scipy.sparse.csr_matrix``)."""
    crow = np.asarray(crow_indices, dtype=np.int64)
    rows = np.repeat(np.arange(len(crow) - 1), np.diff(crow))
    out = SparseTensor(np.stack([rows, np.asarray(col_indices, dtype=np.int64)]), values, shape, "csr")
    if requires_grad:
        out.values.requires_grad_(True)
    return out


def from_dense(x: Any, layout: str = "coo") -> SparseTensor:
    """Sparse copy of the non-zeros of a 2-D array or tensor (values differentiable if ``x`` is)."""
    t = x if isinstance(x, Tensor) else _make(np.asarray(x))
    if t.ndim != 2:
        raise ValueError("from_dense expects a 2-D input")
    r, c = np.nonzero(t.numpy())
    vals = t[_make(r), _make(c)]
    return SparseTensor(np.stack([r, c]), vals, t.shape, layout, coalesced=True)


def eye(n: int, dtype: Any = np.float32) -> SparseTensor:
    i = np.arange(n)
    return SparseTensor(np.stack([i, i]), np.ones(n, dtype=dtype), (n, n), coalesced=True)


def mm(a: SparseTensor, b: Any) -> Tensor:
    """``a @ b`` for sparse ``a`` (``(m, k)``) and dense ``b`` (``(k,)`` or ``(k, n)``)."""
    if not isinstance(a, SparseTensor):
        raise TypeError("mm expects a SparseTensor as its first argument")
    b = b if isinstance(b, Tensor) else _make(np.asarray(b))
    if b.shape[0] != a.shape[1]:
        raise ValueError(f"shape mismatch: {a.shape} @ {tuple(b.shape)}")
    return SpMM.apply(_make(a.rows), _make(a.cols), a.values, b, n_rows=a.shape[0])


def sum(a: SparseTensor, axis: Optional[int] = None) -> Tensor:  # noqa: A001 - mirrors torch.sparse.sum
    """Sum of all entries, or per row (``axis=1``) / column (``axis=0``) as a dense vector."""
    if axis is None:
        return a.values.sum()
    if axis in (1, -1):
        return mm(a, _ops.ones((a.shape[1],), dtype=a.values.dtype))
    if axis == 0:
        return mm(a.T, _ops.ones((a.shape[0],), dtype=a.values.dtype))
    raise ValueError("axis must be None, 0 or 1")


def is_sparse(x: Any) -> bool:
    return isinstance(x, SparseTensor)


Sparse = Union[SparseTensor]
