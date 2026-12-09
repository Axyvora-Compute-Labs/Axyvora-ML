"""Numerical backends behind one interface: NumPy, Numba, Cython, Pythran, NumExpr, Bottleneck, CuPy,
JAX and Dask.

Every optional library is optional: without them everything runs on NumPy. Install groups add them
(``pip install "axyvora-ml[cpu]"``, ``[compile]``, ``[gpu]``, ``[ml]``, ``[distributed]``,
``[symbolic]``, ``[all]``; see ``docs/numeric.md``)::

    import numpy as np
    from axyvora import numeric as nx

    x = np.random.default_rng(0).standard_normal((1000, 1000))
    nx.nanmean(x, axis=0)                       # NumPy (Bottleneck only below 2048 elements)
    nx.evaluate("2*a + sin(a)**2", a=x)         # NumExpr from 2^14 elements when installed
    nx.move_mean(x, 20, axis=1)                 # trailing window, NaN-aware: Bottleneck when installed
    with nx.use_backend("numba"):               # explicit choice: compiled, multithreaded kernels
        nx.move_std(x, 20)
    nx.last_dispatch()                          # which backend ran, and why the others did not
    print(nx.report())                          # what is installed, versions, devices, memory

Rules (``docs/numeric.md`` explains each):

* **The data decides the family.** NumPy arrays run on NumPy-family backends, JAX arrays on JAX,
  CuPy arrays on the GPU, Dask arrays lazily. Mixing families raises :class:`BackendMismatch`:
  nothing is converted implicitly. :func:`to_backend` converts explicitly, without a copy where the
  libraries allow it (``copy=None``), and :func:`array_namespace` gives the module to write
  backend-independent code with.
* **Automatic selection** picks, per operation, the fastest installed backend that does not compile
  code (:data:`AUTO`); Numba, Cython and Pythran run when selected (``backend=``,
  :func:`use_backend`, :func:`set_backend`).
* **Fallback**: a selected backend that cannot run an operation (missing, unsupported dtype, failure)
  is replaced by the family's reference backend with a :class:`NumericFallbackWarning`, or raises
  with ``strict=True``.
"""

from __future__ import annotations

import builtins as _builtins
from typing import Any, Callable, Optional

import numpy as np

from . import _base
from ._base import (
    DISTRIBUTIONS,
    FAMILIES,
    FFTS,
    MOVING,
    OPS,
    REDUCTIONS,
    Backend,
    BackendError,
    BackendMismatch,
    BackendUnavailable,
    ConversionError,
    UnsupportedOperation,
    parse_bytes,
)
from ._convert import array_namespace, to_backend, to_numpy
from ._detect import backend_of, host_memory, memory_info
from ._expr import ExpressionError
from ._ops import (
    evaluate,
    fft,
    ifft,
    irfft,
    matmul,
    max,
    mean,
    min,
    move_max,
    move_mean,
    move_min,
    move_std,
    move_sum,
    move_var,
    nanmax,
    nanmean,
    nanmin,
    nanstd,
    nansum,
    nanvar,
    normal,
    rfft,
    std,
    sum,
    uniform,
    var,
)
from ._registry import (
    AUTO,
    Dispatch,
    NumericFallbackWarning,
    backends,
    current_backend,
    get_backend,
    last_dispatch,
    register,
    set_backend,
    unregister,
    use_backend,
)
from ._transforms import grad, jit, value_and_grad, vmap

# Backends, in registry order: the reference first, then the NumPy-family accelerators, then the
# other array families. Importing them imports none of their libraries.
from . import numpy_backend  # isort: skip
from . import numexpr_backend, bottleneck_backend, scipy_backend  # isort: skip
from . import numba_backend, cython_backend, pythran_backend  # isort: skip
from . import cupy_backend, jax_backend, dask_backend  # isort: skip
from . import labeled, lightweight, optimize, symbolic  # isort: skip

for _module in (numpy_backend, numexpr_backend, bottleneck_backend, scipy_backend, numba_backend, cython_backend,
                pythran_backend, cupy_backend, jax_backend, dask_backend):
    register(_module.backend)
del _module

__all__ = [
    # selection and introspection
    "Backend", "backends", "get_backend", "register", "unregister", "set_backend", "use_backend", "current_backend",
    "last_dispatch", "Dispatch", "info", "report", "devices", "memory_info", "host_memory", "best_backend",
    "AUTO", "OPS", "FAMILIES", "REDUCTIONS", "MOVING", "FFTS", "DISTRIBUTIONS",
    # errors and warnings
    "BackendError", "BackendUnavailable", "BackendMismatch", "UnsupportedOperation", "ConversionError",
    "ExpressionError", "NumericFallbackWarning",
    # arrays
    "backend_of", "to_backend", "to_numpy", "array_namespace", "blockwise", "parse_bytes",
    # operations
    "matmul", "evaluate", "sum", "mean", "std", "var", "min", "max", "nansum", "nanmean", "nanstd", "nanvar",
    "nanmin", "nanmax", "move_sum", "move_mean", "move_std", "move_var", "move_min", "move_max", "fft", "ifft",
    "rfft", "irfft", "normal", "uniform",
    # transforms
    "grad", "value_and_grad", "jit", "vmap",
    # backend and integration modules
    "numpy_backend", "numexpr_backend", "bottleneck_backend", "scipy_backend", "numba_backend", "cython_backend",
    "pythran_backend", "cupy_backend", "jax_backend", "dask_backend", "labeled", "symbolic", "lightweight",
    "optimize",
]


def info() -> list:
    """One dict per registered backend: name, family, kind, availability (and why not), version,
    operations, whether it compiles on first use, and the install command."""
    rows = []
    for name in backends():
        b = get_backend(name)
        reason = b.unavailable_reason()
        rows.append({"name": name, "family": b.family, "kind": b.kind, "available": reason is None,
                     "version": b.version() if reason is None else None, "ops": sorted(b.ops),
                     "compiles": b.compiles, "install": _base.install_hint(b.extra) if b.extra else "(core)",
                     "summary": b.summary, "reason": reason})
    return rows


def devices() -> list:
    """Every device an available backend can run on: the CPU, CUDA GPUs (CuPy), JAX devices (CPU,
    GPU, TPU) and the workers of a connected Dask cluster. Each is a dict with at least
    ``backend``, ``type`` and ``id``."""
    found = []
    for name in backends():
        b = get_backend(name)
        if b.kind == "array" and b.available():
            found.extend(b.devices())
    return found


def best_backend(gpu: bool = True) -> str:
    """The array backend to move data to for speed: ``"cupy"`` with a CUDA GPU, else ``"jax"`` when
    JAX sees a GPU or TPU, else ``"numpy"``. Use it with :func:`to_backend` to write code that uses
    a GPU when there is one and runs on the CPU otherwise::

        xb = best_backend()
        y = matmul(to_backend(a, xb), to_backend(b, xb))
    """
    if gpu:
        if get_backend("cupy").available():
            return "cupy"
        jax = get_backend("jax")
        if jax.available() and any(d["type"] in ("gpu", "tpu") for d in jax.devices()):
            return "jax"
    return "numpy"


def report() -> str:
    """A readable summary: backends (installed or not, versions), devices and memory."""
    lines = ["axyvora.numeric backends", ""]
    width = _builtins.max(len(r["name"]) for r in info())
    for r in info():
        state = f"{r['version'] or 'available'}" if r["available"] else f"missing - {r['install']}"
        extra = " (compiles on first use)" if r["compiles"] and r["available"] else ""
        lines.append(f"  {r['name']:<{width}}  {r['family']:<5}  {state}{extra}")
    mem = host_memory()
    gib = 2.0 ** 30
    lines += ["", f"selection: {current_backend()[0]}" + (" (strict)" if current_backend()[1] else ""), "",
              "devices"]
    for d in devices():
        name = d.get("name") or ""
        lines.append(f"  {d['backend']:<6} {d['type']}:{d['id']}  {name}")
    if mem["total"]:
        avail = f", {mem['available'] / gib:.1f} GiB available" if mem["available"] else ""
        lines += ["", f"host memory: {mem['total'] / gib:.1f} GiB{avail} ({mem['source']})"]
    return "\n".join(lines)


def blockwise(fn: Callable, *arrays: Any, out: Optional[np.ndarray] = None, max_memory: Any = "256MB",
              overhead: int = 4) -> np.ndarray:
    """Apply ``fn`` to blocks of rows of NumPy arrays (including ``np.memmap``), never holding more
    than ``max_memory`` of data at once.

    ``fn`` receives one block of each array (``a[i:j]``) and returns the block of the result. It
    must act row by row (element-wise functions do). Use it to process arrays larger than memory:
    pass memory-mapped inputs and a memory-mapped ``out``. ``overhead`` is how many block-sized
    temporaries ``fn`` is expected to create.

    >>> y = blockwise(lambda a: np.sqrt(a) * 2, np.arange(10.0), max_memory="1KB")
    """
    if not arrays:
        raise ValueError("blockwise needs at least one array")
    for a in arrays:
        if backend_of(a) != "numpy":
            raise BackendMismatch(f"blockwise works on NumPy arrays and memmaps, not {backend_of(a)} arrays")
    lead = arrays[0].shape[0] if arrays[0].ndim else 0
    if any(a.ndim == 0 or a.shape[0] != lead for a in arrays):
        raise ValueError("every array needs the same length along the first axis")
    budget = parse_bytes(max_memory)
    row_bytes = _builtins.sum(int(np.prod(a.shape[1:], dtype=np.int64)) * a.dtype.itemsize for a in arrays)
    if out is not None:
        row_bytes += int(np.prod(out.shape[1:], dtype=np.int64)) * out.dtype.itemsize
    rows = int(_builtins.min(lead, _builtins.max(1, budget // _builtins.max(1, row_bytes * (1 + overhead)))))
    for start in range(0, lead, rows):
        stop = _builtins.min(lead, start + rows)
        block = np.asarray(fn(*(a[start:stop] for a in arrays)))
        if out is None:
            out = np.empty((lead,) + block.shape[1:], dtype=block.dtype)
        out[start:stop] = block
    if out is None:
        out = np.asarray(fn(*arrays))
    return out
