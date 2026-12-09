"""``numpy``: the reference backend. Always available, it is what every NumPy-family accelerator falls
back to and what the tests compare them against.

Element-wise expressions are evaluated in blocks along the first axis when their temporaries would
not fit in memory (``max_memory``, or a quarter of the available RAM), so a 3-term expression over
a large array never holds more than the budget in temporaries. Moving windows are computed exactly
for each window (O(n * window)); the accelerators compute them in O(n).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from . import _base
from ._base import FFTS, MOVING, REDUCTIONS, Backend, as_rows, from_rows
from ._expr import Expr, probe_dtype

__all__ = ["NumpyBackend", "backend", "moving_reference", "MOVING_BLOCK_BYTES"]

#: memory one block of the exact moving-window computation may use
MOVING_BLOCK_BYTES = 64 * 2**20
#: expressions whose temporaries need less than this are never split (no memory query either)
AUTO_BLOCK_THRESHOLD = 256 * 2**20


def _blocks(expr: Expr, env: dict, shape: tuple, dtype: np.dtype, budget: int) -> int:
    """Rows of the leading axis per block so that the temporaries stay within ``budget`` bytes."""
    if not shape or shape[0] <= 1:
        return 0
    sizes = [np.dtype(dtype).itemsize] + [v.dtype.itemsize for v in env.values() if isinstance(v, np.ndarray)]
    row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * max(sizes)
    need = (expr.temporaries + 1) * row_bytes
    return max(1, budget // max(1, need))


def evaluate_numpy(expr: Expr, env: dict, out: Optional[np.ndarray], max_memory: Optional[int]) -> Any:
    """Interpret ``expr`` with NumPy, block by block when the temporaries would exceed the budget."""
    arrays = [v for v in env.values() if isinstance(v, np.ndarray)]
    shape = np.broadcast_shapes(*(a.shape for a in arrays)) if arrays else ()
    budget = max_memory
    if budget is None and shape:
        full = (expr.temporaries + 1) * int(np.prod(shape, dtype=np.int64)) * 8
        if full > AUTO_BLOCK_THRESHOLD:  # only large expressions pay for asking the OS
            available = _available_memory()
            if available and full > available // 4:
                budget = available // 4
    rows = _blocks(expr, env, shape, probe_dtype(expr, env), budget) if budget is not None else 0
    if not rows or rows >= shape[0]:
        result = expr.interpret(np, env)
        if out is None:
            return result
        np.copyto(out, result, casting="same_kind")
        return out
    if out is None:
        out = np.empty(shape, dtype=probe_dtype(expr, env))
    lead = shape[0]
    for start in range(0, lead, rows):
        stop = min(lead, start + rows)
        block = {k: (v[start:stop] if isinstance(v, np.ndarray) and v.ndim == len(shape) and v.shape[0] == lead
                     else v) for k, v in env.items()}
        np.copyto(out[start:stop], expr.interpret(np, block), casting="same_kind")
    return out


def _available_memory() -> Optional[int]:
    from ._detect import host_memory

    try:
        return host_memory()["available"]
    except Exception:  # noqa: BLE001 - planning only
        return None


def moving_reference(x: np.ndarray, window: int, op: str, axis: int, min_count: int, ddof: int,
                     block_bytes: int = MOVING_BLOCK_BYTES) -> np.ndarray:
    """Exact trailing moving-window statistics with Bottleneck's semantics.

    The window at position ``i`` covers ``x[i-window+1 : i+1]`` (fewer at the start); NaNs are
    skipped; a position with fewer than ``min_count`` values (or, for std/var, not more than
    ``ddof``) is NaN. Integer input gives float64, float32 gives float32. Every window is summed on
    its own, in float64, so the result is the most accurate available, at O(n * window) cost.
    """
    x = np.asarray(x)
    out_dtype = np.float32 if x.dtype == np.float32 else np.float64
    rows, shape = as_rows(x, axis)
    nrows, n = rows.shape
    result = np.empty((nrows, n), dtype=out_dtype)
    work = np.concatenate([np.full((nrows, window - 1), np.nan), rows.astype(np.float64, copy=False)], axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(work, window, axis=1)  # (rows, n, window), a view
    per_position = window * 8 * 4
    positions = int(min(n, max(1, block_bytes // per_position)))
    row_block = int(min(nrows, max(1, block_bytes // (per_position * positions))))
    for r0 in range(0, nrows, row_block):
        for p0 in range(0, n, positions):
            w = windows[r0:r0 + row_block, p0:p0 + positions]
            valid = ~np.isnan(w)
            count = valid.sum(axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                if op == "min":
                    value = np.where(valid, w, np.inf).min(axis=-1)
                elif op == "max":
                    value = np.where(valid, w, -np.inf).max(axis=-1)
                else:
                    total = np.where(valid, w, 0.0).sum(axis=-1)
                    if op == "sum":
                        value = total
                    else:
                        mean = total / np.maximum(count, 1)
                        if op == "mean":
                            value = mean
                        else:
                            dev = np.where(valid, w - mean[..., None], 0.0)
                            var = (dev * dev).sum(axis=-1) / (count - ddof)
                            value = np.where(count > ddof, var if op == "var" else np.sqrt(var), np.nan)
            result[r0:r0 + row_block, p0:p0 + positions] = np.where(count >= min_count, value, np.nan)
    return from_rows(result, shape, axis)


def generator(seed: Any) -> np.random.Generator:
    """A NumPy ``Generator`` from an int, ``None``, a ``SeedSequence`` or a ``Generator`` (used as is)."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def random_numpy(rng: np.random.Generator, dist: str, shape: tuple, dtype: Any, a: float, b: float) -> np.ndarray:
    dtype = np.dtype(dtype or np.float64)
    if dist == "normal":
        out = rng.standard_normal(shape, dtype=dtype)
        if b != 1:
            out *= dtype.type(b)
        if a != 0:
            out += dtype.type(a)
    else:
        out = rng.random(shape, dtype=dtype)
        if (b - a) != 1:
            out *= dtype.type(b - a)
        if a != 0:
            out += dtype.type(a)
    return out


class NumpyBackend(Backend):
    """The reference implementation of every operation, on NumPy."""

    name = "numpy"
    family = "numpy"
    kind = "array"
    requires = ("numpy",)
    extra = ""
    ops = frozenset(_base.OPS)
    summary = "reference implementation (always available); exact moving windows"

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        return None

    def matmul(self, a: Any, b: Any) -> Any:
        return np.matmul(a, b)

    def evaluate(self, expr: Expr, env: dict, out: Any, max_memory: Optional[int]) -> Any:
        return evaluate_numpy(expr, env, out, max_memory)

    def reduce(self, x: Any, op: str, axis: Any, ddof: int) -> Any:
        assert op in REDUCTIONS
        if op in ("std", "var", "nanstd", "nanvar"):
            return getattr(np, op)(x, axis=axis, ddof=ddof)
        return getattr(np, op)(x, axis=axis)

    def moving(self, x: Any, window: int, op: str, axis: int, min_count: int, ddof: int) -> Any:
        assert op in MOVING
        return moving_reference(x, window, op, axis, min_count, ddof)

    def fft(self, x: Any, kind: str, n: Optional[int], axis: int, norm: Optional[str]) -> Any:
        assert kind in FFTS
        return getattr(np.fft, kind)(x, n=n, axis=axis, norm=norm)

    def random(self, dist: str, shape: tuple, seed: Any, dtype: Any, a: float, b: float) -> Any:
        return random_numpy(generator(seed), dist, shape, dtype, a, b)

    def namespace(self) -> Any:
        return np

    def devices(self) -> list:
        from ._detect import cpu_name, host_memory

        mem = host_memory()
        return [{"backend": "numpy", "type": "cpu", "id": 0, "name": cpu_name(), "threads": _base.threads(),
                 "total": mem["total"], "free": mem["available"]}]


backend = NumpyBackend()
