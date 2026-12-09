"""The interface every numerical backend implements, the errors, and helpers the backends share."""

from __future__ import annotations

import importlib
import os
import re
import sys
import threading
from typing import Any, Optional

import numpy as np

__all__ = ["BackendError", "BackendUnavailable", "BackendMismatch", "UnsupportedOperation", "ConversionError",
           "Backend", "FAMILIES", "OPS", "REDUCTIONS", "MOVING", "FFTS", "DISTRIBUTIONS", "install_hint"]


class BackendError(Exception):
    """Base class of the errors raised by :mod:`axyvora.numeric`."""


class BackendUnavailable(BackendError, ImportError):
    """A backend's library, device or compiler is missing. The message says what to install."""


class BackendMismatch(BackendError, TypeError):
    """Arrays of different backends were mixed, or an array does not belong to the requested backend.

    Nothing is converted behind your back: convert explicitly with :func:`axyvora.numeric.to_backend`.
    """


class UnsupportedOperation(BackendError, NotImplementedError):
    """The backend does not implement the operation for these arguments (raised in strict mode)."""


class ConversionError(BackendError, ValueError):
    """An explicit conversion cannot be done as asked: without a copy, or without losing precision."""


#: array families: the array type a backend computes on. Accelerators (Numba, NumExpr, ...) belong to the
#: ``numpy`` family: they take and return NumPy arrays.
FAMILIES = ("numpy", "cupy", "jax", "dask")

#: the operations behind the unified interface
OPS = {
    "matmul": "matrix product (NumPy broadcasting rules)",
    "evaluate": "element-wise expression such as '2*a + sin(b)**2'",
    "reduce": "sum, mean, std, var, min, max and their NaN-skipping forms",
    "moving": "trailing moving-window sum, mean, std, var, min and max (NaN-aware)",
    "fft": "fft, ifft, rfft and irfft along one axis",
    "random": "normal and uniform random numbers from a seed",
}

REDUCTIONS = ("sum", "mean", "std", "var", "min", "max", "nansum", "nanmean", "nanstd", "nanvar", "nanmin", "nanmax")
MOVING = ("sum", "mean", "std", "var", "min", "max")
FFTS = ("fft", "ifft", "rfft", "irfft")
DISTRIBUTIONS = ("normal", "uniform")

_PIP = 'pip install "axyvora-ml[{extra}]"'


def install_hint(extra: str) -> str:
    """The pip command that installs an optional dependency group (with the platform it needs, if not this one)."""
    hint = _PIP.format(extra=extra)
    if extra in ("gpu", "cuda") and sys.platform == "darwin":  # [gpu] installs nothing on macOS
        hint += " on Linux or Windows with an NVIDIA GPU (CuPy has no macOS build)"
    return hint


class Backend:
    """One numerical backend.

    A subclass names its libraries in ``requires`` and implements the operations listed in ``ops``.
    Libraries are imported on first use (:meth:`load`), so registering a backend costs nothing.
    """

    #: registry name, e.g. ``"numba"``
    name = ""
    #: the array family it computes on (see :data:`FAMILIES`)
    family = "numpy"
    #: ``"array"``: has its own array type; ``"accelerator"``: speeds up operations on its family's arrays
    kind = "accelerator"
    #: modules imported by :meth:`load`
    requires: tuple = ()
    #: the ``pip install "axyvora-ml[...]"`` group that provides it
    extra = ""
    #: compiles code on first use (JIT or ahead of time): never picked by automatic selection
    compiles = False
    #: operations implemented
    ops: frozenset = frozenset()
    #: one line for :func:`axyvora.numeric.info`
    summary = ""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._mods: Optional[dict] = None
        self._error: Optional[str] = None

    # -- availability -------------------------------------------------------------------------------- #
    def load(self) -> dict:
        """Import the backend's libraries (once) and return them by module name.

        Raises :class:`BackendUnavailable`, with the install command, when one is missing.
        """
        mods = self._mods
        if mods is not None:
            return mods
        with self._lock:
            if self._mods is not None:
                return self._mods
            if self._error is not None:
                raise BackendUnavailable(self._error)
            try:
                mods = {m: importlib.import_module(m) for m in self.requires}
                self._setup(mods)
            except BackendUnavailable as e:
                self._error = str(e)
                raise
            except Exception as e:  # noqa: BLE001 - ImportError, or a broken installation
                self._error = (f"the {self.name} backend is unavailable ({type(e).__name__}: {e}); "
                               f"install it with: {install_hint(self.extra)}")
                raise BackendUnavailable(self._error) from e
            self._mods = mods
            return mods

    def _setup(self, mods: dict) -> None:
        """Checks after import (a device, a compiler); raise :class:`BackendUnavailable` to refuse."""

    def available(self) -> bool:
        """``True`` when :meth:`load` succeeds."""
        try:
            self.load()
            return True
        except BackendUnavailable:
            return False

    def unavailable_reason(self) -> Optional[str]:
        """Why :meth:`available` is ``False`` (``None`` when it is available)."""
        try:
            self.load()
            return None
        except BackendUnavailable as e:
            return str(e)

    def version(self) -> Optional[str]:
        """Version of the backend's main library, or ``None`` when it is not installed."""
        try:
            mod = self.load()[self.requires[0]]
        except (BackendUnavailable, IndexError):
            return None
        return str(getattr(mod, "__version__", "") or "") or None

    def devices(self) -> list:
        """Devices this backend can run on (dicts as in :func:`axyvora.numeric.devices`)."""
        return [{"backend": self.name, "type": "cpu", "id": 0}] if self.family in ("numpy", "dask") else []

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        """``None`` when this backend runs ``op`` on these arguments, otherwise the reason it does not.

        ``auto`` is ``True`` during automatic selection, where a backend may also decline inputs too
        small to profit from it.
        """
        return None if op in self.ops else f"{self.name} does not implement {op}"

    # -- operations (subclasses override those in `ops`) ---------------------------------------------- #
    def _unsupported(self, op: str) -> Any:
        raise UnsupportedOperation(f"the {self.name} backend does not implement {op}")

    def matmul(self, a: Any, b: Any) -> Any:
        return self._unsupported("matmul")

    def evaluate(self, expr: Any, env: dict, out: Any, max_memory: Optional[int]) -> Any:
        return self._unsupported("evaluate")

    def reduce(self, x: Any, op: str, axis: Optional[int], ddof: int) -> Any:
        return self._unsupported("reduce")

    def moving(self, x: Any, window: int, op: str, axis: int, min_count: int, ddof: int) -> Any:
        return self._unsupported("moving")

    def fft(self, x: Any, kind: str, n: Optional[int], axis: int, norm: Optional[str]) -> Any:
        return self._unsupported("fft")

    def random(self, dist: str, shape: tuple, seed: Any, dtype: Any, a: float, b: float) -> Any:
        return self._unsupported("random")

    # -- arrays of this family (array backends) ------------------------------------------------------ #
    def namespace(self) -> Any:
        """The NumPy-compatible module of this family (``numpy``, ``cupy``, ``jax.numpy``, ``dask.array``)."""
        raise UnsupportedOperation(f"{self.name} has no array namespace of its own")

    def from_numpy(self, x: np.ndarray, *, device: Any, dtype: Any, copy: Optional[bool], chunks: Any) -> Any:
        """A NumPy array as an array of this family (see :func:`axyvora.numeric.to_backend`)."""
        raise UnsupportedOperation(f"{self.name} has no array type of its own")

    def to_numpy(self, x: Any, copy: Optional[bool]) -> np.ndarray:
        """An array of this family in host memory."""
        raise UnsupportedOperation(f"{self.name} has no array type of its own")

    def convert(self, x: Any, *, device: Any, dtype: Any, copy: Optional[bool], chunks: Any) -> Any:
        """Change device, dtype or chunks of an array already in this family."""
        raise UnsupportedOperation(f"{self.name} has no array type of its own")

    def __repr__(self) -> str:
        return f"<numeric backend {self.name!r} ({self.family} family)>"


# -- helpers for the NumPy-family kernels ------------------------------------------------------------- #
def float_dtype(dtype: Any) -> Optional[np.dtype]:
    """``float32``/``float64`` for inputs the compiled kernels handle, else ``None``."""
    d = np.dtype(dtype)
    return d if d in (np.float32, np.float64) else None


def as_rows(x: np.ndarray, axis: int) -> tuple:
    """``(rows, shape)``: ``x`` as a C-contiguous 2-D array with ``axis`` last (a view when possible).

    ``shape`` is the shape of ``x`` with ``axis`` moved last, for :func:`from_rows`.
    """
    moved = np.moveaxis(x, axis, -1)
    n = moved.shape[-1] if moved.ndim else 1
    rows = np.ascontiguousarray(moved).reshape(-1, n)
    return rows, moved.shape


def from_rows(rows: np.ndarray, shape: tuple, axis: int) -> np.ndarray:
    """Inverse of :func:`as_rows` for a result with the same shape (a view)."""
    return np.moveaxis(rows.reshape(shape), -1, axis)


_UNITS = {"": 1, "B": 1, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "KIB": 2**10, "MIB": 2**20,
          "GIB": 2**30, "TIB": 2**40}


def parse_bytes(value: Any) -> Optional[int]:
    """``512 * 2**20``, ``"512MB"``, ``"1.5 GiB"`` -> bytes (``None`` passes through)."""
    if value is None:
        return None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if value <= 0:
            raise ValueError(f"a memory size must be positive, got {value}")
        return int(value)
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([A-Za-z]*)\s*", str(value))
    unit = m.group(2).upper() if m else None
    if not m or unit not in _UNITS or float(m.group(1)) <= 0:
        raise ValueError(f"cannot read {value!r} as a memory size (examples: 2**28, '256MB', '1.5GiB')")
    return int(float(m.group(1)) * _UNITS[unit])


def threads() -> int:
    """CPU threads available to this process."""
    try:
        return max(1, len(os.sched_getaffinity(0)))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def chunks_per_row(rows: int, n: int, min_chunk: int, nthreads: int) -> int:
    """How many independent chunks to cut each row into so that ``rows * chunks`` tasks keep threads busy."""
    if nthreads <= 1 or rows >= nthreads:
        return 1
    return int(max(1, min(4 * nthreads // rows, n // max(1, min_chunk))))


def combine_sums(sums: np.ndarray, counts: np.ndarray) -> tuple:
    """Totals and counts per row from per-chunk partial sums."""
    return sums.sum(axis=1), counts.sum(axis=1)


def combine_moments(counts: np.ndarray, means: np.ndarray, m2s: np.ndarray) -> tuple:
    """Merge per-chunk (count, mean, M2) moments row by row (Chan et al.), returning per-row triples."""
    n = counts[:, 0].astype(np.float64)
    mean = means[:, 0].copy()
    m2 = m2s[:, 0].copy()
    for k in range(1, counts.shape[1]):
        nb = counts[:, k].astype(np.float64)
        total = n + nb
        safe = np.where(total > 0, total, 1.0)
        delta = means[:, k] - mean
        mean = np.where(total > 0, mean + delta * nb / safe, 0.0)
        m2 = m2 + m2s[:, k] + delta * delta * n * nb / safe
        n = total
    return n, mean, m2
