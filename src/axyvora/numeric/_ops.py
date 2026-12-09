"""The operations of the unified interface. Each validates its arguments once, then dispatches.

Arguments are checked here, before any backend runs, so an error in the call (a bad axis, a window
longer than the data) is reported as such instead of looking like a backend failure.
"""

from __future__ import annotations

import operator
from typing import Any, Callable, Optional

import numpy as np

from ._base import DISTRIBUTIONS, FFTS, MOVING, REDUCTIONS, parse_bytes
from ._detect import backend_of
from ._expr import ExpressionError, parse
from ._registry import dispatch

__all__ = ["matmul", "evaluate", "sum", "mean", "std", "var", "min", "max", "nansum", "nanmean", "nanstd", "nanvar",
           "nanmin", "nanmax", "move_sum", "move_mean", "move_std", "move_var", "move_min", "move_max", "fft", "ifft",
           "rfft", "irfft", "normal", "uniform"]


_AxisError = np.exceptions.AxisError if hasattr(np, "exceptions") else np.AxisError  # noqa: NPY201 - NumPy < 1.25


def _coerce(be: Any, values: tuple) -> tuple:
    """Python lists and tuples become arrays of the backend's family; numbers stay numbers."""
    out = []
    for v in values:
        if isinstance(v, (list, tuple)) and backend_of(v) is None:
            if be.family == "numpy":
                v = np.asarray(v)
            else:
                from ._convert import to_backend

                v = to_backend(v, be.family)
        out.append(v)
    return tuple(out)


def _shape(x: Any) -> tuple:
    shape = getattr(x, "shape", None)
    return tuple(shape) if shape is not None else np.shape(x)


def _axis(axis: Any, ndim: int, name: str = "axis") -> int:
    try:
        axis = operator.index(axis)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {type(axis).__name__}") from None
    if not -ndim <= axis < ndim:
        raise _AxisError(axis, ndim)
    return axis % ndim


# -- matmul and expressions --------------------------------------------------------------------------- #
def matmul(a: Any, b: Any, *, backend: Optional[str] = None) -> Any:
    """Matrix product with NumPy's ``matmul`` rules, on the backend of ``a`` and ``b``.

    NumPy uses its BLAS, CuPy cuBLAS, JAX XLA's dot, Dask a blocked product (lazy).
    """
    if len(_shape(a)) == 0 or len(_shape(b)) == 0:
        raise ValueError("matmul: scalar operands are not allowed, use '*' instead")
    return dispatch("matmul", (a, b), lambda be: be.matmul(*_coerce(be, (a, b))), backend=backend, args=(a, b))


def evaluate(expression: Any, local_dict: Optional[dict] = None, *, backend: Optional[str] = None,
             out: Any = None, max_memory: Any = None, **arrays: Any) -> Any:
    """Evaluate an element-wise expression, e.g. ``evaluate("2*a + sin(b)**2", a=x, b=y)``.

    Variables come from ``local_dict`` and keyword arguments. The language is described in
    :mod:`axyvora.numeric._expr`: arithmetic, comparisons, ``& | ~``, ``where`` and common math
    functions; nothing outside that whitelist is ever evaluated.

    ``out`` receives the result (NumPy family). ``max_memory`` (bytes or ``"256MB"``) bounds the
    temporaries of the NumPy backend, which then works block by block; NumExpr and Numba create no
    full-size temporaries at all. Automatic selection uses NumExpr for large NumPy inputs.
    """
    expr = parse(expression)
    env = dict(local_dict or {})
    env.update(arrays)
    missing = [v for v in expr.variables if v not in env]
    if missing:
        raise ExpressionError(f"no value given for {', '.join(map(repr, missing))} in {expr.text!r}")
    env = {k: env[k] for k in expr.variables}
    budget = parse_bytes(max_memory)
    inputs = tuple(env.values()) + ((out,) if out is not None else ())

    def run(be: Any) -> Any:
        values = dict(zip(env, _coerce(be, tuple(env.values()))))
        return be.evaluate(expr, values, out, budget)

    return dispatch("evaluate", inputs, run, backend=backend, args=(expr, env, out))


# -- reductions ------------------------------------------------------------------------------------- #
def _check_axis(x: Any, axis: Any) -> Any:
    ndim = len(_shape(x))
    if axis is None:
        return None
    if isinstance(axis, tuple):
        axes = tuple(_axis(a, ndim) for a in axis)
        if len(set(axes)) != len(axes):
            raise ValueError("repeated axis")
        return axes
    return _axis(axis, ndim)


def _reduction(op: str) -> Callable:
    with_ddof = op in ("std", "var", "nanstd", "nanvar")
    skip = op.startswith("nan")
    base = op[3:] if skip else op

    def reduce_(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any:
        if isinstance(x, (list, tuple)):
            x = np.asarray(x)
        axis = _check_axis(x, axis)
        if ddof != 0 and not with_ddof:
            raise TypeError(f"{op}() takes no ddof")
        if not isinstance(ddof, (int, np.integer)) or ddof < 0:
            raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}")
        return dispatch("reduce", (x,), lambda be: be.reduce(x, op, axis, int(ddof)), backend=backend,
                        args=(x, op, axis, ddof))

    reduce_.__name__ = reduce_.__qualname__ = op
    what = {"sum": "Sum", "mean": "Mean", "std": "Standard deviation", "var": "Variance", "min": "Minimum",
            "max": "Maximum"}[base]
    nan_note = (" ignoring NaNs (all-NaN slices give NaN; ``nansum`` gives 0)" if skip
                else " (a NaN anywhere in a slice makes it NaN)")
    ddof_note = " ``ddof`` is the delta degrees of freedom, as in NumPy." if with_ddof else ""
    reduce_.__doc__ = (f"{what} over ``axis`` (``None``: all elements){nan_note}, like ``numpy.{op}``."
                       f"{ddof_note}\n\n    Automatic selection uses Bottleneck for NaN-skipping reductions "
                       "of NumPy arrays when it is installed; Numba, Cython and Pythran are explicit choices.\n")
    return reduce_


# -- moving windows ---------------------------------------------------------------------------------- #
def _moving(op: str) -> Callable:
    with_ddof = op in ("std", "var")

    def move(x: Any, window: int, *, axis: int = -1, min_count: Optional[int] = None, ddof: int = 0,
             backend: Optional[str] = None) -> Any:
        if isinstance(x, (list, tuple)):
            x = np.asarray(x)
        shape = _shape(x)
        if not shape:
            raise ValueError(f"move_{op} needs an array with at least one dimension")
        axis = _axis(axis, len(shape))
        n = shape[axis]
        try:
            window = operator.index(window)
        except TypeError:
            raise TypeError(f"window must be an integer, got {type(window).__name__}") from None
        if not 1 <= window <= n:
            raise ValueError(f"window ({window}) must be between 1 and the length of the axis ({n})")
        min_count = window if min_count is None else operator.index(min_count)
        if not 1 <= min_count <= window:
            raise ValueError(f"min_count ({min_count}) must be between 1 and window ({window})")
        if ddof != 0 and not with_ddof:
            raise TypeError(f"move_{op}() takes no ddof")
        if not isinstance(ddof, (int, np.integer)) or ddof < 0:
            raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}")
        return dispatch("moving", (x,), lambda be: be.moving(x, window, op, axis, min_count, int(ddof)),
                        backend=backend, args=(x, window, op, axis, min_count, ddof))

    move.__name__ = move.__qualname__ = f"move_{op}"
    what = {"sum": "sum", "mean": "mean", "std": "standard deviation", "var": "variance", "min": "minimum",
            "max": "maximum"}[op]
    move.__doc__ = (
        f"Trailing moving-window {what} along ``axis``, with Bottleneck's semantics.\n\n"
        "    Position ``i`` uses ``x[i-window+1 : i+1]`` (fewer values at the start); NaNs are skipped; a position "
        "with fewer\n    than ``min_count`` values (default: ``window``) is NaN"
        + (", and so is one with ``ddof`` values or fewer" if with_ddof else "")
        + ". Float32 input gives float32,\n    everything else float64.\n")
    return move


# -- FFT -------------------------------------------------------------------------------------------- #
def _fft(kind: str) -> Callable:
    def transform(x: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None, *,
                  backend: Optional[str] = None) -> Any:
        if isinstance(x, (list, tuple)):
            x = np.asarray(x)
        shape = _shape(x)
        if not shape:
            raise ValueError(f"{kind} needs an array with at least one dimension")
        axis = _axis(axis, len(shape))
        if n is not None and (operator.index(n) < 1):
            raise ValueError(f"invalid number of data points ({n}) specified")
        if norm not in (None, "backward", "ortho", "forward"):
            raise ValueError(f'norm must be None, "backward", "ortho" or "forward", got {norm!r}')
        return dispatch("fft", (x,), lambda be: be.fft(x, kind, n, axis, norm), backend=backend,
                        args=(x, kind, n, axis, norm))

    transform.__name__ = transform.__qualname__ = kind
    transform.__doc__ = (f"``numpy.fft.{kind}`` on the backend of ``x``. Automatic selection uses ``scipy.fft`` "
                         "(multithreaded across\n    independent transforms) for large NumPy inputs.\n")
    return transform


# -- random numbers ---------------------------------------------------------------------------------- #
def _shape_arg(shape: Any) -> tuple:
    if isinstance(shape, (int, np.integer)):
        shape = (int(shape),)
    shape = tuple(operator.index(s) for s in shape)
    if any(s < 0 for s in shape):
        raise ValueError(f"negative dimensions are not allowed: {shape}")
    return shape


def _random(dist: str, shape: Any, seed: Any, dtype: Any, a: float, b: float, backend: Optional[str]) -> Any:
    assert dist in DISTRIBUTIONS
    shape = _shape_arg(shape)
    if dtype is not None and np.dtype(dtype) not in (np.float32, np.float64):
        raise TypeError(f"random numbers are float32 or float64, not {np.dtype(dtype)}")
    return dispatch("random", (), lambda be: be.random(dist, shape, seed, dtype, a, b), backend=backend,
                    args=(dist, shape, seed, dtype))


def normal(shape: Any, *, loc: float = 0.0, scale: float = 1.0, seed: Any = None, dtype: Any = None,
           backend: Optional[str] = None) -> Any:
    """Normally distributed numbers in an array of the selected backend (NumPy unless one is selected).

    The same ``seed`` gives the same numbers on the same backend: NumPy's ``default_rng(seed)``
    stream, JAX's ``random.key(seed)``, CuPy's and Dask's generators (Dask's also depend on the
    chunks). Different backends give different numbers. ``dtype`` defaults to the backend's
    default float (float64, or float32 for JAX without 64-bit mode).
    """
    if scale < 0:
        raise ValueError("scale must be non-negative")
    return _random("normal", shape, seed, dtype, loc, scale, backend)


def uniform(shape: Any, *, low: float = 0.0, high: float = 1.0, seed: Any = None, dtype: Any = None,
            backend: Optional[str] = None) -> Any:
    """Uniform numbers in ``[low, high)``, in an array of the selected backend; see :func:`normal`."""
    if not high >= low:
        raise ValueError("high must be at least low")
    return _random("uniform", shape, seed, dtype, low, high, backend)


# The public functions. Defined last: `sum`, `min` and `max` shadow the builtins in this module.
nansum, nanmean = _reduction("nansum"), _reduction("nanmean")
nanstd, nanvar = _reduction("nanstd"), _reduction("nanvar")
nanmin, nanmax = _reduction("nanmin"), _reduction("nanmax")
mean, std, var = _reduction("mean"), _reduction("std"), _reduction("var")
sum, min, max = _reduction("sum"), _reduction("min"), _reduction("max")
move_sum, move_mean, move_std, move_var = _moving("sum"), _moving("mean"), _moving("std"), _moving("var")
move_min, move_max = _moving("min"), _moving("max")
fft, ifft, rfft, irfft = _fft("fft"), _fft("ifft"), _fft("rfft"), _fft("irfft")
assert {*REDUCTIONS, *(f"move_{m}" for m in MOVING), *FFTS} <= set(__all__)
