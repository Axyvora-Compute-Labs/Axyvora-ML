"""``numba``: JIT-compiled, multithreaded kernels for NumPy arrays.

* Reductions and moving windows run the loop kernels of ``_kernels.py``, compiled with
  ``numba.njit(parallel=True, cache=True)``: rows, and long rows cut into chunks, are spread over
  Numba's threads. The compiled code is cached on disk, so later processes skip compilation.
* :func:`~axyvora.numeric.evaluate` compiles the expression into a parallel ufunc
  (``numba.vectorize(target="parallel")``): one pass, no temporaries, broadcasting as in NumPy.
  These compile once per expression and input types in each process (generated code cannot use
  Numba's disk cache).
* :func:`axyvora.numeric.jit` with ``backend="numba"`` is ``numba.njit``.

Numba compiles on first use (measured costs in ``docs/numeric-benchmarks.md``), so automatic
selection never picks it: select it with ``backend="numba"`` or :func:`~axyvora.numeric.use_backend`.
Sums accumulate per thread and are then combined, so they can differ from NumPy's pairwise sums in
the last digits.
"""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

from ._compiled import KernelBackend
from ._expr import Expr, float32_numbers

__all__ = ["NumbaBackend", "backend", "set_threads", "get_threads"]

_KERNELS = ("sum_partials", "moment_partials", "minmax_partials", "move_sum", "move_var", "move_minmax")


class _Compiled:
    pass


class NumbaBackend(KernelBackend):
    name = "numba"
    requires = ("numba",)
    extra = "cpu"
    ops = frozenset({"evaluate", "reduce", "moving"})
    parallel = True
    summary = "JIT-compiled parallel kernels and fused element-wise ufuncs"

    def __init__(self) -> None:
        super().__init__()
        self._kernels: Optional[_Compiled] = None
        self._ufuncs: dict = {}
        self._ufunc_lock = threading.Lock()

    def kernels(self) -> Any:
        if self._kernels is None:
            numba = self.load()["numba"]
            from . import _kernels  # it imports numba (0.3 s): only when this backend runs, not with axyvora.numeric

            with self._lock:
                if self._kernels is None:
                    compiled = _Compiled()
                    for name in _KERNELS:
                        setattr(compiled, name, numba.njit(parallel=True, cache=True, nogil=True)(
                            getattr(_kernels, name)))
                    self._kernels = compiled
        return self._kernels

    def nthreads(self) -> int:
        return int(self.load()["numba"].get_num_threads())

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        if op != "evaluate":
            return super().check(op, args, kwargs, auto)
        expr, env, out = args
        arrays = [v for v in env.values() if isinstance(v, np.ndarray)]
        if not arrays:
            return "numba ufuncs need at least one array"
        bad = {str(a.dtype) for a in arrays if a.dtype.kind not in "biufc" or a.dtype == np.float16}
        if bad:
            return f"numba ufuncs do not take {', '.join(sorted(bad))}"
        return None

    def evaluate(self, expr: Expr, env: dict, out: Any, max_memory: Optional[int]) -> Any:
        numba = self.load()["numba"]
        numbers, result = float32_numbers(expr, env)
        arrays = [v.dtype for v in env.values() if isinstance(v, np.ndarray)]
        types = tuple(v.dtype if isinstance(v, np.ndarray) else np.result_type(*arrays, v) for v in env.values())
        key = (expr.text, tuple(env), types, result)
        ufunc = self._ufuncs.get(key)
        if ufunc is None:
            with self._ufunc_lock:
                ufunc = self._ufuncs.get(key)
                if ufunc is None:
                    namespace: dict = {"np": np}
                    # generated from the validated expression tree: whitelisted np functions, `v_`-prefixed names
                    # Python numbers NumPy computes in float32 become float32 constants (see float32_numbers)
                    replace = {id(node): f"np.float32({src!r})" if kind == "num" else f"np.float32(v_{src})"
                               for node, (kind, src) in numbers}
                    source = expr.scalar_source(replace=replace)
                    exec(compile(source, f"<axyvora.numeric: {expr.text}>", "exec"), namespace)
                    signature = numba.from_dtype(result)(*(numba.from_dtype(t) for t in types))
                    ufunc = numba.vectorize([signature], target="parallel")(namespace["_kernel"])
                    self._ufuncs[key] = ufunc
        args = [v if isinstance(v, np.ndarray) else np.asarray(v, dtype=t) for v, t in zip(env.values(), types)]
        return ufunc(*args, out=out) if out is not None else ufunc(*args)


def set_threads(n: int) -> int:
    """Set the number of threads Numba's parallel kernels use; returns the previous number."""
    numba = backend.load()["numba"]
    previous = int(numba.get_num_threads())
    numba.set_num_threads(int(n))
    return previous


def get_threads() -> int:
    """Threads Numba's parallel kernels use in this thread."""
    return int(backend.load()["numba"].get_num_threads())


backend = NumbaBackend()
