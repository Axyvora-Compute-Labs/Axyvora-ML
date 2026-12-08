"""Ragged tensors: batches whose rows have different lengths, stored without padding.

::

    import axyvora as ax

    rt = ax.ragged.constant([[1.0, 2.0, 3.0], [], [4.0, 5.0]])
    rt.row_lengths()                        # array([3, 0, 2])
    rt.to_tensor()                          # padded (3, 3) Tensor
    ax.ragged.reduce_mean(rt, axis=1)       # per-row means (an empty row gives nan, as in TensorFlow)

    ids = ax.ragged.RaggedTensor.from_row_lengths(token_ids, lengths)
    emb = ax.ragged.map_values(embedding, ids)        # embed every token, keep the rows
    bags = ax.ragged.reduce_mean(emb, axis=1)         # (rows, dim) bag-of-embeddings

The layout matches TensorFlow's ``tf.RaggedTensor`` with one ragged dimension. ``values`` holds
every row's items back to back, with shape ``(total, *inner)``. ``row_splits`` is an int64 array
of shape ``(rows + 1,)``, and row ``i`` is ``values[row_splits[i]:row_splits[i + 1]]``. Gradients
flow through ``values``: row reductions, padding (``to_tensor``), indexing, arithmetic and
``map_values`` are all differentiable. The row partition is fixed. Padding a batch wastes
``rows * max_len - total`` slots; the ragged form computes only on the ``total`` real items.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import ops as _ops
from ._tensor import Function, Tensor, _make
from .ops._helpers import xp_of

__all__ = ["RaggedTensor", "constant", "from_rows", "boolean_mask", "map_values", "reduce_sum", "reduce_mean",
           "reduce_max", "reduce_min", "softmax", "concat", "is_ragged"]


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #
def _rowids(splits: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(splits) - 1, dtype=np.int64), np.diff(splits))


def _identity(kind: str, dtype: np.dtype) -> Any:
    if kind == "sum":
        return 0
    if dtype.kind == "f":
        return -np.inf if kind == "max" else np.inf
    info = np.iinfo(dtype) if dtype.kind in "iu" else None
    if info is None:
        return False if kind == "max" else True
    return info.min if kind == "max" else info.max


class RaggedRowReduce(Function):
    """Sum, max or min over each row of contiguous ``values`` delimited by ``splits``."""

    @staticmethod
    def forward(ctx, values, splits, kind):
        xp = xp_of(values)
        lengths = np.diff(splits)
        out = xp.full((len(lengths),) + values.shape[1:], _identity(kind, values.dtype), dtype=values.dtype)
        nonempty = lengths > 0
        if nonempty.any():
            ufunc = {"sum": xp.add, "max": xp.maximum, "min": xp.minimum}[kind]
            out[nonempty] = ufunc.reduceat(values, splits[:-1][nonempty], axis=0)
        return out

    @staticmethod
    def backward(ctx, g):
        values, splits = ctx.inputs
        rows = _make(_rowids(splits.data))
        spread = g[rows]  # (total, *inner): each item gets its row's gradient
        if ctx.attrs["kind"] == "sum":
            return spread, None
        hit = values.data == ctx.output.data[rows.data]  # items equal to their row's max (or min)
        lengths = np.diff(splits.data)
        counts = np.ones((len(lengths),) + hit.shape[1:], dtype=values.dtype)
        nonempty = lengths > 0
        if nonempty.any():
            counts[nonempty] = np.add.reduceat(hit.astype(values.dtype), splits.data[:-1][nonempty], axis=0)
        share = _make((hit / np.maximum(counts, 1)[rows.data]).astype(values.dtype))
        return spread * share, None  # ties split the gradient, like Tensor.max()


class RaggedToDense(Function):
    """Scatter ``values`` into a ``shape`` tensor of ``default`` at ``(rows, cols)``."""

    @staticmethod
    def forward(ctx, values, rows, cols, shape, default):
        xp = xp_of(values)
        out = xp.full(tuple(shape), default, dtype=values.dtype)
        out[rows, cols] = values
        return out

    @staticmethod
    def backward(ctx, g):
        _, rows, cols = ctx.inputs
        return g[rows, cols], None, None


# --------------------------------------------------------------------------- #
# the tensor
# --------------------------------------------------------------------------- #
class RaggedTensor:
    """``values`` (``(total, *inner)``) split into rows by ``row_splits`` (``(rows + 1,)``).

    Build one with :func:`constant`, :func:`from_rows`, :meth:`from_row_splits`,
    :meth:`from_row_lengths`, :meth:`from_value_rowids` or :meth:`from_tensor`.
    """

    __array_ufunc__ = None  # numpy defers to the reflected operators (array + ragged -> ragged)

    def __init__(self, values: Any, row_splits: Any, validate: bool = True) -> None:
        self.values = values if isinstance(values, Tensor) else _make(np.asarray(values))
        splits = np.asarray(row_splits.numpy() if isinstance(row_splits, Tensor) else row_splits)
        if validate:
            if splits.ndim != 1 or splits.size < 1:
                raise ValueError("row_splits must be a 1-D array with at least one entry")
            if splits.dtype.kind not in "iu":
                raise TypeError(f"row_splits must be integers, got {splits.dtype}")
            if self.values.ndim < 1:
                raise ValueError("values must have at least one dimension (the items of all rows)")
            if splits[0] != 0 or np.any(np.diff(splits) < 0):
                raise ValueError("row_splits must start at 0 and never decrease")
            if splits[-1] != self.values.shape[0]:
                raise ValueError(f"row_splits ends at {int(splits[-1])} but there are {self.values.shape[0]} values")
        self.row_splits = splits.astype(np.int64, copy=False)
        self._rowids: Optional[np.ndarray] = None

    # -- constructors ------------------------------------------------------ #
    @classmethod
    def from_row_splits(cls, values: Any, row_splits: Any, validate: bool = True) -> "RaggedTensor":
        return cls(values, row_splits, validate=validate)

    @classmethod
    def from_row_lengths(cls, values: Any, row_lengths: Any, validate: bool = True) -> "RaggedTensor":
        lengths = np.asarray(row_lengths.numpy() if isinstance(row_lengths, Tensor) else row_lengths)
        if validate and np.any(lengths < 0):
            raise ValueError("row_lengths must be non-negative")
        return cls(values, np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]), validate=validate)

    @classmethod
    def from_value_rowids(cls, values: Any, value_rowids: Any, nrows: Optional[int] = None,
                          validate: bool = True) -> "RaggedTensor":
        """Rows from the row index of each value (sorted: ``[0, 0, 2, 2, 2]`` means row 1 is empty)."""
        ids = np.asarray(value_rowids.numpy() if isinstance(value_rowids, Tensor) else value_rowids, np.int64)
        if validate and ids.size and (ids[0] < 0 or np.any(np.diff(ids) < 0)):
            raise ValueError("value_rowids must be non-negative and sorted")
        n = int(nrows) if nrows is not None else (int(ids[-1]) + 1 if ids.size else 0)
        if validate and ids.size and ids[-1] >= n:
            raise ValueError(f"value_rowids refers to row {int(ids[-1])} but nrows={n}")
        return cls.from_row_lengths(values, np.bincount(ids, minlength=n), validate=validate)

    @classmethod
    def from_tensor(cls, tensor: Any, lengths: Any = None, padding: Any = None) -> "RaggedTensor":
        """Rows of a padded ``(rows, cols, *inner)`` tensor: the first ``lengths[i]`` items of row ``i``.

        With ``padding`` instead of ``lengths``, trailing items equal to ``padding`` are dropped.
        """
        t = tensor if isinstance(tensor, Tensor) else _make(np.asarray(tensor))
        if t.ndim < 2:
            raise ValueError("from_tensor needs at least 2 dimensions (rows, cols, ...)")
        n, width = t.shape[0], t.shape[1]
        if lengths is not None and padding is not None:
            raise ValueError("pass lengths or padding, not both")
        if lengths is not None:
            lens = np.minimum(np.asarray(lengths.numpy() if isinstance(lengths, Tensor) else lengths, np.int64), width)
        elif padding is not None:
            item_is_pad = t.numpy() == padding
            if item_is_pad.ndim > 2:
                item_is_pad = item_is_pad.reshape(n, width, -1).all(axis=2)
            keep = ~item_is_pad
            # length = 1 + position of the last non-padding item
            lens = np.where(keep.any(axis=1), width - np.argmax(keep[:, ::-1], axis=1), 0).astype(np.int64)
        else:
            lens = np.full(n, width, dtype=np.int64)
        splits = np.concatenate([[0], np.cumsum(lens)])
        rows = _rowids(splits)
        cols = np.arange(splits[-1], dtype=np.int64) - splits[:-1][rows]
        return cls(t[_make(rows), _make(cols)], splits, validate=False)

    # -- structure --------------------------------------------------------- #
    @property
    def flat_values(self) -> Tensor:
        return self.values

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    @property
    def inner_shape(self) -> tuple:
        return tuple(self.values.shape[1:])

    @property
    def shape(self) -> tuple:
        """``(rows, None, *inner)``: ``None`` marks the ragged dimension."""
        return (self.nrows(), None) + self.inner_shape

    @property
    def ndim(self) -> int:
        return 2 + len(self.inner_shape)

    @property
    def requires_grad(self) -> bool:
        return self.values.requires_grad

    def nrows(self) -> int:
        return len(self.row_splits) - 1

    def __len__(self) -> int:
        return self.nrows()

    def row_lengths(self) -> np.ndarray:
        return np.diff(self.row_splits)

    def row_starts(self) -> np.ndarray:
        return self.row_splits[:-1]

    def row_limits(self) -> np.ndarray:
        return self.row_splits[1:]

    def value_rowids(self) -> np.ndarray:
        """The row of every value (``(total,)`` int64)."""
        if self._rowids is None:
            self._rowids = _rowids(self.row_splits)
        return self._rowids

    def bounding_shape(self) -> tuple:
        lengths = self.row_lengths()
        return (self.nrows(), int(lengths.max()) if lengths.size else 0) + self.inner_shape

    def with_values(self, values: Any) -> "RaggedTensor":
        """Same rows, new values (``values.shape[0]`` must equal the number of items)."""
        v = values if isinstance(values, Tensor) else _make(np.asarray(values))
        if v.ndim < 1 or v.shape[0] != self.values.shape[0]:
            raise ValueError(f"with_values needs {self.values.shape[0]} values, got shape {v.shape}")
        out = RaggedTensor(v, self.row_splits, validate=False)
        out._rowids = self._rowids
        return out

    # -- conversion -------------------------------------------------------- #
    def _positions(self) -> tuple[np.ndarray, np.ndarray]:
        rows = self.value_rowids()
        return rows, np.arange(len(rows), dtype=np.int64) - self.row_splits[:-1][rows]

    def to_tensor(self, default_value: Any = 0, shape: Optional[Sequence[Optional[int]]] = None) -> Tensor:
        """Pad to a dense ``(rows, max_len, *inner)`` tensor (differentiable).

        ``shape=(rows, width)`` pads or truncates every row to ``width``. ``None`` entries keep
        the bounding size.
        """
        full = list(self.bounding_shape())
        if shape is not None:
            for i, s in enumerate(shape):
                if s is not None:
                    full[i] = int(s)
            if full[0] != self.nrows():
                raise ValueError(f"shape[0] must be the number of rows ({self.nrows()})")
        rows, cols = self._positions()
        keep = cols < full[1]
        values = self.values
        if not keep.all():
            rows, cols = rows[keep], cols[keep]
            values = values[_make(np.flatnonzero(keep))]
        return RaggedToDense.apply(values, _make(rows), _make(cols), shape=tuple(full),
                                   default=float(default_value) if self.dtype.kind == "f" else default_value)

    def row_mask(self, width: Optional[int] = None) -> Tensor:
        """``(rows, width)`` boolean mask: ``True`` where a row has an item (for attention masks)."""
        w = self.bounding_shape()[1] if width is None else int(width)
        return _make(np.arange(w)[None, :] < self.row_lengths()[:, None])

    def to_list(self) -> list:
        v = self.values.numpy()
        return [v[s:e].tolist() for s, e in zip(self.row_splits[:-1], self.row_splits[1:])]

    def numpy(self) -> list:
        """One NumPy array per row."""
        v = self.values.numpy()
        return [v[s:e] for s, e in zip(self.row_splits[:-1], self.row_splits[1:])]

    def detach(self) -> "RaggedTensor":
        return self.with_values(self.values.detach())

    def astype(self, dtype: Any) -> "RaggedTensor":
        return self.with_values(self.values.astype(dtype))

    # -- indexing ---------------------------------------------------------- #
    def __getitem__(self, index: Any) -> Any:
        """``rt[i]`` is row ``i`` (a Tensor); ``rt[a:b]`` and ``rt[[i, j]]`` select rows (ragged)."""
        n = self.nrows()
        if isinstance(index, (int, np.integer)):
            i = int(index) + (n if index < 0 else 0)
            if not 0 <= i < n:
                raise IndexError(f"row {index} out of range for {n} rows")
            return self.values[int(self.row_splits[i]):int(self.row_splits[i + 1])]
        if isinstance(index, slice):
            start, stop, step = index.indices(n)
            if step == 1:
                stop = max(stop, start)
                a, b = int(self.row_splits[start]), int(self.row_splits[stop])
                return RaggedTensor(self.values[a:b], self.row_splits[start:stop + 1] - a, validate=False)
            index = np.arange(start, stop, step)
        idx = np.asarray(index.numpy() if isinstance(index, Tensor) else index)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        idx = np.where(idx < 0, idx + n, idx).astype(np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= n):
            raise IndexError(f"row index out of range for {n} rows")
        starts, lengths = self.row_splits[:-1][idx], self.row_lengths()[idx]
        splits = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
        owner = _rowids(splits)
        gather = starts[owner] + (np.arange(splits[-1], dtype=np.int64) - splits[:-1][owner])
        return RaggedTensor(self.values[_make(gather)], splits, validate=False)

    def __iter__(self):
        for i in range(self.nrows()):
            yield self[i]

    # -- arithmetic -------------------------------------------------------- #
    def _operand(self, other: Any) -> Any:
        """``other`` lined up with ``self.values``."""
        if isinstance(other, RaggedTensor):
            if other.nrows() != self.nrows() or not np.array_equal(other.row_splits, self.row_splits):
                raise ValueError("ragged operands need identical row_splits")
            return other.values
        if isinstance(other, (int, float, bool, np.number)):
            return other
        t = other if isinstance(other, Tensor) else _make(np.asarray(other))
        if t.ndim <= len(self.inner_shape):
            return t  # broadcasts against each item
        if t.ndim == self.ndim and t.shape[1] == 1 and t.shape[0] in (1, self.nrows()):
            per_row = t.reshape((t.shape[0],) + tuple(t.shape[2:]))
            return per_row if t.shape[0] == 1 else per_row[_make(self.value_rowids())]  # one value per row
        raise ValueError(f"cannot broadcast a {tuple(t.shape)} tensor against a ragged tensor of shape {self.shape}; "
                         "use a scalar, an inner-shaped tensor or a (rows, 1, ...) tensor")

    def _binary(self, other: Any, fn: Callable[[Any, Any], Tensor], reflected: bool = False) -> "RaggedTensor":
        o = self._operand(other)
        return self.with_values(fn(o, self.values) if reflected else fn(self.values, o))

    def __add__(self, other: Any) -> "RaggedTensor":
        return self._binary(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> "RaggedTensor":
        return self._binary(other, lambda a, b: a + b, reflected=True)

    def __sub__(self, other: Any) -> "RaggedTensor":
        return self._binary(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> "RaggedTensor":
        return self._binary(other, lambda a, b: a - b, reflected=True)

    def __mul__(self, other: Any) -> "RaggedTensor":
        return self._binary(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> "RaggedTensor":
        return self._binary(other, lambda a, b: a * b, reflected=True)

    def __truediv__(self, other: Any) -> "RaggedTensor":
        return self._binary(other, lambda a, b: a / b)

    def __rtruediv__(self, other: Any) -> "RaggedTensor":
        return self._binary(other, lambda a, b: a / b, reflected=True)

    def __pow__(self, other: Any) -> "RaggedTensor":
        return self._binary(other, lambda a, b: a ** b)

    def __neg__(self) -> "RaggedTensor":
        return self.with_values(-self.values)

    def __abs__(self) -> "RaggedTensor":
        return self.with_values(abs(self.values))

    # -- reductions (methods mirror the module functions) ----------------- #
    def sum(self, axis: Optional[int] = None) -> Any:
        return reduce_sum(self, axis)

    def mean(self, axis: Optional[int] = None) -> Any:
        return reduce_mean(self, axis)

    def max(self, axis: Optional[int] = None) -> Any:
        return reduce_max(self, axis)

    def min(self, axis: Optional[int] = None) -> Any:
        return reduce_min(self, axis)

    def __repr__(self) -> str:
        rows = self.to_list() if self.values.shape[0] <= 64 else "..."
        grad = ", requires_grad=True" if self.requires_grad else ""
        return f"<RaggedTensor {rows} shape={self.shape} dtype={self.dtype}{grad}>"


# --------------------------------------------------------------------------- #
# construction helpers
# --------------------------------------------------------------------------- #
def constant(rows: Sequence[Any], dtype: Any = None) -> RaggedTensor:
    """A ragged tensor from nested Python lists: ``constant([[1, 2], [], [3]])``.

    Items may themselves be lists of a fixed shape (``[[[1, 2]], [[3, 4], [5, 6]]]`` has inner
    shape ``(2,)``).
    """
    arrays = [np.asarray(r, dtype=dtype) for r in rows]
    if any(a.ndim == 0 for a in arrays):
        raise ValueError("every row must be a list (use [[1, 2], [3]], not [1, [2, 3]])")
    nonempty = [a for a in arrays if a.size]
    inner = nonempty[0].shape[1:] if nonempty else ()
    for a in arrays:
        if a.size and a.shape[1:] != inner:
            raise ValueError(f"every item needs the same shape: got {a.shape[1:]} and {inner}")
    kind = np.result_type(*nonempty) if nonempty else np.dtype(dtype or np.float32)
    if dtype is None and kind.kind == "f":
        from .dtypes import get_default_dtype

        kind = np.dtype(get_default_dtype())
    values = (np.concatenate([a.reshape((-1,) + inner) for a in arrays]).astype(kind, copy=False)
              if nonempty else np.zeros((0,) + inner, dtype=kind))
    lengths = [a.shape[0] if a.size else 0 for a in arrays]
    return RaggedTensor.from_row_lengths(values, lengths)


def from_rows(rows: Sequence[Any]) -> RaggedTensor:
    """Stack variable-length rows (Tensors keep their gradients) into one ragged tensor."""
    rows = list(rows)
    if not rows:
        raise ValueError("from_rows needs at least one row")
    tensors = [r if isinstance(r, Tensor) else _make(np.asarray(r)) for r in rows]
    for t in tensors:
        if t.ndim < 1:
            raise ValueError("every row needs at least one dimension")
    lengths = [t.shape[0] for t in tensors]
    values = _ops.concatenate(tensors, 0) if len(tensors) > 1 else tensors[0]
    return RaggedTensor.from_row_lengths(values, lengths)


def boolean_mask(data: Any, mask: Any) -> RaggedTensor:
    """Row ``i`` keeps ``data[i, j]`` where ``mask[i, j]`` is true (``data``: ``(rows, cols, ...)``)."""
    t = data if isinstance(data, Tensor) else _make(np.asarray(data))
    m = np.asarray(mask.numpy() if isinstance(mask, Tensor) else mask, dtype=bool)
    if m.shape != tuple(t.shape[:2]):
        raise ValueError(f"mask shape {m.shape} must match the first two dimensions of data {tuple(t.shape[:2])}")
    rows, cols = np.nonzero(m)
    return RaggedTensor.from_row_lengths(t[_make(rows.astype(np.int64)), _make(cols.astype(np.int64))],
                                         m.sum(axis=1))


def is_ragged(x: Any) -> bool:
    return isinstance(x, RaggedTensor)


def map_values(fn: Callable[..., Any], rt: RaggedTensor, *more: Any) -> RaggedTensor:
    """Apply ``fn`` to the values of ``rt`` (and of further ragged arguments with the same rows).

    ``fn`` must return one item per input item (the leading dimension is kept), for example a
    layer applied to every token: ``map_values(embedding, token_ids)``.
    """
    args = [rt.values] + [m.values if isinstance(m, RaggedTensor) else m for m in more]
    for m in more:
        if isinstance(m, RaggedTensor) and not np.array_equal(m.row_splits, rt.row_splits):
            raise ValueError("ragged arguments to map_values need identical row_splits")
    out = fn(*args)
    if not isinstance(out, Tensor):
        out = _make(np.asarray(out))
    if out.ndim < 1 or out.shape[0] != rt.values.shape[0]:
        raise ValueError(f"map_values: fn returned shape {tuple(out.shape)} for {rt.values.shape[0]} items")
    return rt.with_values(out)


# --------------------------------------------------------------------------- #
# reductions
# --------------------------------------------------------------------------- #
def _axis(rt: RaggedTensor, axis: Optional[int]) -> Optional[int]:
    if axis is None:
        return None
    a = int(axis) + (rt.ndim if axis < 0 else 0)
    if not 0 <= a < rt.ndim:
        raise ValueError(f"axis {axis} out of range for a ragged tensor with {rt.ndim} dimensions")
    return a


def _reduce(rt: RaggedTensor, axis: Optional[int], kind: str) -> Any:
    if not isinstance(rt, RaggedTensor):
        raise TypeError("expected a RaggedTensor")
    a = _axis(rt, axis)
    v = rt.values
    if a is None:
        return getattr(v, kind)() if v.shape[0] else _make(np.asarray(_identity(kind, v.dtype), dtype=v.dtype))
    if a == 1:
        return RaggedRowReduce.apply(v, _make(rt.row_splits), kind=kind)
    if a == 0:  # across rows, position by position: (max_len, *inner)
        dense = rt.to_tensor(default_value=_identity(kind, v.dtype))
        return getattr(dense, kind)(0)
    return rt.with_values(getattr(v, kind)(a - 1))


def reduce_sum(rt: RaggedTensor, axis: Optional[int] = None) -> Any:
    """Sum over ``axis``: 1 = within each row (``(rows, *inner)``), 0 = across rows, ``None`` = everything."""
    return _reduce(rt, axis, "sum")


def reduce_max(rt: RaggedTensor, axis: Optional[int] = None) -> Any:
    """Maximum over ``axis``; an empty row gives ``-inf`` (the smallest integer for int values)."""
    return _reduce(rt, axis, "max")


def reduce_min(rt: RaggedTensor, axis: Optional[int] = None) -> Any:
    """Minimum over ``axis``; an empty row gives ``inf`` (the largest integer for int values)."""
    return _reduce(rt, axis, "min")


def _reciprocal(counts: np.ndarray, dtype: np.dtype, inner: tuple) -> Tensor:
    """``1 / counts`` with ``nan`` for empty rows, so the mean of an empty row is ``nan`` without warnings."""
    kind = dtype if dtype.kind == "f" else np.dtype(np.float32)
    inv = np.full(counts.shape, np.nan, dtype=kind)
    np.divide(1, counts, out=inv, where=counts > 0)
    return _make(inv.reshape((-1,) + (1,) * len(inner)))


def reduce_mean(rt: RaggedTensor, axis: Optional[int] = None) -> Any:
    """Mean over ``axis``; an empty row gives ``nan`` (0 / 0), as in TensorFlow."""
    a = _axis(rt, axis)
    if a is None:
        return rt.values.mean()
    if a == 1:
        return reduce_sum(rt, 1) * _reciprocal(rt.row_lengths(), rt.dtype, rt.inner_shape)
    if a == 0:
        counts = (rt.row_lengths()[:, None] > np.arange(rt.bounding_shape()[1])[None, :]).sum(axis=0)
        return reduce_sum(rt, 0) * _reciprocal(counts, rt.dtype, rt.inner_shape)
    return rt.with_values(rt.values.mean(a - 1))


def softmax(rt: RaggedTensor, axis: int = 1) -> RaggedTensor:
    """Softmax within each row (attention over variable-length sets)."""
    if _axis(rt, axis) != 1:
        raise ValueError("ragged softmax runs over the ragged dimension (axis=1)")
    rows = _make(rt.value_rowids())
    peak = RaggedRowReduce.apply(rt.values.detach(), _make(rt.row_splits), kind="max")
    shifted = (rt.values - peak[rows]).exp()
    denom = RaggedRowReduce.apply(shifted, _make(rt.row_splits), kind="sum")
    return rt.with_values(shifted / denom[rows])


def concat(rts: Sequence[RaggedTensor], axis: int = 0) -> RaggedTensor:
    """``axis=0`` stacks the rows of several tensors; ``axis=1`` joins row ``i`` of each, end to end."""
    rts = list(rts)
    if not rts:
        raise ValueError("concat needs at least one ragged tensor")
    if any(r.inner_shape != rts[0].inner_shape for r in rts):
        raise ValueError("ragged tensors in concat need the same inner shape")
    values = _ops.concatenate([r.values for r in rts], 0) if len(rts) > 1 else rts[0].values
    if axis == 0:
        lengths = np.concatenate([r.row_lengths() for r in rts])
        return RaggedTensor.from_row_lengths(values, lengths)
    if axis != 1:
        raise ValueError("concat supports axis=0 (rows) and axis=1 (within rows)")
    n = rts[0].nrows()
    if any(r.nrows() != n for r in rts):
        raise ValueError("concat(axis=1) needs the same number of rows in every tensor")
    lens = np.stack([r.row_lengths() for r in rts])  # (tensors, rows)
    out_splits = np.concatenate([[0], np.cumsum(lens.sum(axis=0), dtype=np.int64)])
    before = np.cumsum(lens, axis=0) - lens  # items of earlier tensors in the same row
    positions = []
    for k, r in enumerate(rts):
        rows = r.value_rowids()
        within = np.arange(r.values.shape[0], dtype=np.int64) - r.row_splits[:-1][rows]
        positions.append(out_splits[:-1][rows] + before[k][rows] + within)
    pos = np.concatenate(positions)  # output slot of every concatenated input item
    gather = np.empty_like(pos)
    gather[pos] = np.arange(len(pos), dtype=np.int64)
    return RaggedTensor(values[_make(gather)], out_splits, validate=False)
