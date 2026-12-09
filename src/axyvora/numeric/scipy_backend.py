"""``scipy``: ``scipy.fft`` for NumPy arrays.

Chosen automatically for the FFT functions on one transform of at least :data:`AUTO_MIN_SINGLE`
points, or a batch of at least :data:`AUTO_MIN_SIZE` elements. Measured with NumPy 2.5 and SciPy 1.18
(``docs/numeric-benchmarks.md``): one complex transform is 1.5x faster at 2^12 points, 1.8x at 2^14
and 4.5x at 2^20 (``rfft``: a tie at 2^12, 1.3x to 1.7x from 2^16); batches gain 1.25x at 2^14
elements and 4.8x to 6.4x from 2^18, but lose below 2^12 (0.45x for 8 x 256), where starting the
worker threads costs more than the transforms. The single-transform gain is not threading
(``workers=1`` is as fast); ``workers`` splits the transforms of a batch across cores.
Results match ``numpy.fft`` up to floating-point rounding. Output dtypes follow NumPy's (which keeps
float32 precision from NumPy 2.0 on and upcasts before), so the backend never changes the output type.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._base import Backend, threads

__all__ = ["ScipyBackend", "backend", "AUTO_MIN_SIZE", "AUTO_MIN_SINGLE", "WORKERS"]

#: smallest batch (elements in all) for which automatic selection uses scipy.fft
AUTO_MIN_SIZE = 2**14
#: smallest single transform (points) for which automatic selection uses scipy.fft
AUTO_MIN_SINGLE = 2**12
#: threads scipy.fft may use (``None``: all usable cores)
WORKERS: Optional[int] = None


class ScipyBackend(Backend):
    name = "scipy"
    family = "numpy"
    requires = ("scipy.fft",)
    extra = "cpu"
    ops = frozenset({"fft"})
    summary = "scipy.fft: faster transforms from 2^12 points, batches spread over cores"

    def version(self) -> Optional[str]:
        try:
            import scipy

            return scipy.__version__
        except ImportError:
            return None

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        if op != "fft":
            return f"scipy does not implement {op} here"
        x = args[0]
        if not isinstance(x, np.ndarray):
            return "scipy.fft works on NumPy arrays"
        if auto:
            single = x.size == x.shape[args[3]]
            least = AUTO_MIN_SINGLE if single else AUTO_MIN_SIZE
            if x.size < least:
                what = "points in one transform" if single else "elements in a batch"
                return f"fewer than {least} {what}: numpy.fft is as fast or faster"
        return None

    def fft(self, x: np.ndarray, kind: str, n: Optional[int], axis: int, norm: Optional[str]) -> Any:
        sfft = self.load()["scipy.fft"]
        out = getattr(sfft, kind)(x, n=n, axis=axis, norm=norm, workers=WORKERS or threads())
        return out.astype(_numpy_dtype(kind, x.dtype), copy=False)


_DTYPES: dict = {}


def _numpy_dtype(kind: str, dtype: np.dtype) -> np.dtype:
    """The dtype ``numpy.fft.<kind>`` returns for ``dtype`` input (NumPy 2 keeps float32, NumPy 1 does not)."""
    key = (kind, np.dtype(dtype))
    found = _DTYPES.get(key)
    if found is None:
        found = _DTYPES[key] = getattr(np.fft, kind)(np.zeros(4, dtype=dtype)).dtype
    return found


backend = ScipyBackend()
