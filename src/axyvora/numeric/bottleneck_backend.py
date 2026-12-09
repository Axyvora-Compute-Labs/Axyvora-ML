"""``bottleneck``: C implementations of NaN-skipping reductions and moving windows for NumPy arrays.

Chosen automatically for every ``move_*`` function on float32/float64 NumPy arrays: its moving
windows are O(n) running computations, where the NumPy reference recomputes every window. For the
NaN-skipping reductions (``nansum``, ``nanmean``, ``nanstd``, ``nanvar``, ``nanmin``, ``nanmax``) it is
chosen only below :data:`AUTO_MAX_SIZE` elements: it has less call overhead than NumPy's ``nan*``
functions, but NumPy 2's SIMD loops are faster on larger arrays (docs/numeric-benchmarks.md).

Accuracy. Bottleneck accumulates float32 in float32, in one running pass. NumPy sums pairwise, so
for float32 data Bottleneck is far less accurate (measured, 4e6 values: ``nansum`` relative error
1.8e-5 against NumPy's 1.7e-9, ``nanstd`` 1.8e-3 against 1.6e-8; a 20-value ``move_mean`` drifts by
8e-5 for values near 3). This backend therefore

* declines float32 ``nansum``/``nanmean``/``nanstd``/``nanvar`` (NumPy runs them, with a
  :class:`~axyvora.numeric.NumericFallbackWarning` if Bottleneck was requested by name), and
* computes float32 ``move_sum``/``move_mean``/``move_std``/``move_var`` in float64, in blocks of at
  most :data:`BLOCK_BYTES`, and rounds the result to float32 (about 30 % slower than Bottleneck's
  float32 path, error at float32 rounding level). ``move_min``/``move_max`` are exact and run natively.

Other differences from NumPy that this backend smooths over: Bottleneck returns Python floats for
float32 reductions over all elements (returned here as ``numpy.float32``, like NumPy), and its
all-NaN results carry no ``RuntimeWarning``. Where a window holds ``ddof`` values or fewer,
Bottleneck's ``move_std``/``move_var`` return ``inf``, ``nan`` or ``-0.0`` (Bottleneck 1.6.1); those
positions are set to NaN here, NumPy's answer for a variance without degrees of freedom.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._base import Backend, as_rows, float_dtype, from_rows

__all__ = ["BottleneckBackend", "backend", "AUTO_MAX_SIZE", "BLOCK_BYTES"]

_REDUCTIONS = ("nansum", "nanmean", "nanstd", "nanvar", "nanmin", "nanmax")
_SUMS = ("nansum", "nanmean", "nanstd", "nanvar")
_RUNNING_SUMS = ("sum", "mean", "std", "var")
#: largest input (elements) for which automatic selection uses Bottleneck for a reduction
AUTO_MAX_SIZE = 2**11
#: float64 working memory per block when a float32 moving sum/mean/std/var is computed in float64
BLOCK_BYTES = 8 * 2**20


class BottleneckBackend(Backend):
    name = "bottleneck"
    family = "numpy"
    requires = ("bottleneck",)
    extra = "cpu"
    ops = frozenset({"reduce", "moving"})
    summary = "NaN-skipping reductions and O(n) moving windows in C"

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        if op not in self.ops:
            return f"bottleneck does not implement {op}"
        x = args[0]
        if not isinstance(x, np.ndarray):
            return "bottleneck works on NumPy arrays"
        if float_dtype(x.dtype) is None:
            return f"bottleneck is used for float32/float64 here, not {x.dtype}"
        if op == "reduce":
            if args[1] not in _REDUCTIONS:
                return f"bottleneck has no {args[1]} (only NaN-skipping reductions)"
            if isinstance(args[2], tuple):
                return "bottleneck reduces over one axis or all of them"
            if x.size == 0:
                return "empty input: NumPy's behaviour applies"
            if x.dtype == np.float32 and args[1] in _SUMS:
                return "bottleneck accumulates float32 in float32 (NumPy's pairwise sum is far more accurate)"
            if auto and x.size > AUTO_MAX_SIZE:
                return f"more than {AUTO_MAX_SIZE} elements: NumPy's reductions are faster"
        return None

    def reduce(self, x: np.ndarray, op: str, axis: Optional[int], ddof: int) -> Any:
        bn = self.load()["bottleneck"]
        fn = getattr(bn, op)
        result = fn(x, axis=axis, ddof=ddof) if op in ("nanstd", "nanvar") else fn(x, axis=axis)
        return x.dtype.type(result) if axis is None or x.ndim == 1 else result

    def moving(self, x: np.ndarray, window: int, op: str, axis: int, min_count: int, ddof: int) -> Any:
        bn = self.load()["bottleneck"]
        if x.dtype == np.float32 and op in _RUNNING_SUMS:
            return _in_float64(bn, x, window, op, axis, min_count, ddof)
        return _move(bn, x, window, op, axis, min_count, ddof)


def _move(bn: Any, x: np.ndarray, window: int, op: str, axis: int, min_count: int, ddof: int) -> np.ndarray:
    fn = getattr(bn, f"move_{op}")
    if op not in ("std", "var"):
        return fn(x, window, min_count=min_count, axis=axis)
    out = fn(x, window, min_count=min_count, axis=axis, ddof=ddof)
    if ddof >= min_count:
        # Bottleneck returns inf, nan or -0.0 where a window holds ddof values or fewer; NumPy's
        # answer (and every other backend's) is NaN
        count = bn.move_sum((x == x).astype(x.dtype), window, min_count=1, axis=axis)
        out[count <= ddof] = np.nan
    return out


def _in_float64(bn: Any, x: np.ndarray, window: int, op: str, axis: int, min_count: int,
                ddof: int) -> np.ndarray:
    """A float32 running sum/mean/std/var computed on float64 blocks, rounded to float32."""
    moved = np.moveaxis(x, axis, -1)
    # 1-D and 2-D inputs are blocked as views; only higher dimensions need as_rows (maybe a copy)
    rows = moved.reshape(1, -1) if moved.ndim == 1 else moved if moved.ndim == 2 else as_rows(x, axis)[0]
    shape = moved.shape
    nrows, n = rows.shape
    out = np.empty((nrows, n), dtype=np.float32)
    per_block = BLOCK_BYTES // 8
    if n <= per_block:  # blocks of whole rows
        step = max(1, per_block // max(n, 1))
        for r0 in range(0, nrows, step):
            block = rows[r0:r0 + step].astype(np.float64)
            out[r0:r0 + step] = _move(bn, block, window, op, 1, min_count, ddof)
    else:  # long rows: blocks along the row, each with the window - 1 values before it
        step = max(window, per_block)
        for r in range(nrows):
            for start in range(0, n, step):
                lo, stop = max(0, start - window + 1), min(n, start + step)
                block = rows[r, lo:stop].astype(np.float64)
                out[r, start:stop] = _move(bn, block, window, op, 0, min_count, ddof)[start - lo:]
    return from_rows(out, shape, axis)


backend = BottleneckBackend()
