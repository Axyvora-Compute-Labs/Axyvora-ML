"""Lightweight numerical libraries, evaluated as backends: RustyNum and tinynumpy.

Both were installed and exercised on 2026-12-08 (Python 3.13, macOS arm64); the evidence is in
:data:`EVALUATION` and ``docs/numeric.md``. Neither became a backend:

* **RustyNum** (``rustynum`` 0.1.7, Rust/SIMD) has its own ``NumArray`` type but no interchange with
  NumPy: it accepts only Python lists, so moving one million float64 values in took 43 ms and out
  68 ms, while NumPy computes their mean in about 0.5 ms. Its own reductions are quick (mean of the
  same million values: 0.2 ms) once data is inside. It publishes no wheels for Python 3.14, and its
  last release was in May 2025. :func:`to_rustynum` and :func:`from_rustynum` are the explicit
  converters, for code that keeps data in RustyNum.
* **tinynumpy** (1.2.1, pure Python, last release 2016) fails element-wise arithmetic on Python 3.13
  (``a + a`` and ``a * a`` raise ``TypeError``), so it cannot serve as a fallback.

The core installation stays light without them: NumPy is the only required dependency and has
wheels for every supported platform; it is the standard fallback for everything here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._base import BackendUnavailable, ConversionError

__all__ = ["EVALUATION", "rustynum_available", "to_rustynum", "from_rustynum"]

#: what was measured for each library, and the decision
EVALUATION = {
    "rustynum": {
        "version": "0.1.7", "checked": "2026-12-08", "decision": "explicit converters only",
        "numpy_interop": "none: NumArray(list) only; NumArray(ndarray) raises TypeError",
        "measured": {"to_rustynum_1M_float64_ms": 43.0, "from_rustynum_1M_float64_ms": 68.4,
                     "rustynum_mean_1M_ms": 0.22, "numpy_mean_1M_ms": 0.45},
        "maintenance": "last release 2025-05; no cp314 wheels",
    },
    "tinynumpy": {
        "version": "1.2.1", "checked": "2026-12-08", "decision": "rejected",
        "defect": "ndarray + ndarray and ndarray * ndarray raise TypeError on Python 3.13",
        "maintenance": "last release 2016",
    },
}


def rustynum_available() -> bool:
    """Whether ``rustynum`` can be imported."""
    try:
        import rustynum  # noqa: F401
    except ImportError:
        return False
    return True


def _rn() -> Any:
    try:
        import rustynum
    except ImportError as e:
        raise BackendUnavailable("rustynum is not installed (pip install rustynum; no wheels for Python 3.14)") from e
    return rustynum


def to_rustynum(x: Any) -> Any:
    """A NumPy float32/float64 array (1-D or 2-D) as a ``rustynum.NumArray``. Always copies, through a
    Python list: about 43 ms per million values."""
    rn = _rn()
    x = np.asarray(x)
    if x.dtype not in (np.float32, np.float64):
        raise ConversionError(f"RustyNum arrays are float32 or float64, not {x.dtype}")
    if x.ndim not in (1, 2):
        raise ConversionError("RustyNum conversion handles 1-D and 2-D arrays")
    out = rn.NumArray(x.ravel().tolist(), dtype=str(x.dtype))
    return out.reshape(list(x.shape)) if x.ndim == 2 else out


def from_rustynum(a: Any, dtype: Any = None) -> np.ndarray:
    """A ``rustynum.NumArray`` as a NumPy array (a copy, through a Python list)."""
    return np.array(a.tolist(), dtype=dtype or getattr(a, "dtype", None) or np.float64)
