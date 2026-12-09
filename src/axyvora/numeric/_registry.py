"""The backend registry, backend selection and the dispatcher every operation goes through.

Selection rules:

* The array family comes from the inputs (:func:`~axyvora.numeric.backend_of`). Mixed families raise
  :class:`BackendMismatch`; nothing is converted implicitly.
* ``"auto"`` (the default) tries the family's backends in the order of :data:`AUTO`, skipping those
  not installed or that decline the arguments (dtype, size). Backends that compile code on first use
  (Numba, Cython, Pythran) are never chosen automatically: select them explicitly.
* A named backend (``backend="numba"``, :func:`use_backend`, :func:`set_backend`) runs when it can.
  When it cannot (not installed, dtype not supported, or it fails at run time) the family's reference
  backend runs instead and a :class:`NumericFallbackWarning` says so, once per reason. With
  ``strict=True`` that situation raises instead.
* :func:`last_dispatch` reports what ran and why for the last operation in this thread.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import time
import warnings
from typing import Any, Callable, Iterator, NamedTuple, Optional

from ._base import Backend, BackendMismatch, BackendUnavailable, UnsupportedOperation
from ._detect import family_of

__all__ = ["register", "unregister", "get_backend", "backends", "set_backend", "use_backend", "current_backend",
           "last_dispatch", "Dispatch", "NumericFallbackWarning", "AUTO", "dispatch"]


class NumericFallbackWarning(RuntimeWarning):
    """A selected backend could not run an operation and the family's reference backend ran instead."""


class Dispatch(NamedTuple):
    """What :func:`dispatch` did for one operation."""

    op: str
    #: the backend that ran
    backend: str
    #: ``"auto"`` or the backend that was asked for
    requested: str
    family: str
    #: ``(backend, reason)`` for every candidate that did not run
    skipped: tuple
    #: wall-clock seconds of the backend call
    seconds: float

    @property
    def fell_back(self) -> bool:
        """``True`` when a requested backend was replaced by another one."""
        return self.requested != "auto" and self.backend != self.requested


_BACKENDS: dict = {}
#: the backends axyvora.numeric registers itself
BUILTIN = ("numpy", "numexpr", "bottleneck", "scipy", "numba", "cython", "pythran", "cupy", "jax", "dask")
#: the reference backend of each family: the fallback for everything in it
BASE = {"numpy": "numpy", "cupy": "cupy", "jax": "jax", "dask": "dask"}

#: automatic selection order per (family, operation); measured in docs/numeric-benchmarks.md
AUTO = {
    ("numpy", "matmul"): ("numpy",),
    ("numpy", "evaluate"): ("numexpr", "numpy"),
    ("numpy", "reduce"): ("bottleneck", "numpy"),
    ("numpy", "moving"): ("bottleneck", "numpy"),
    ("numpy", "fft"): ("scipy", "numpy"),
    ("numpy", "random"): ("numpy",),
}

_default: tuple = ("auto", False)
_context: contextvars.ContextVar = contextvars.ContextVar("axyvora_numeric_backend", default=None)
_local = threading.local()
_warned: set = set()
_warn_lock = threading.Lock()


def register(backend: Backend) -> Backend:
    """Add ``backend`` to the registry (replacing one of the same name) and return it."""
    if not backend.name:
        raise ValueError("a backend needs a name")
    _BACKENDS[backend.name] = backend
    return backend


def unregister(name: str) -> Backend:
    """Remove a backend added with :func:`register` (built-in backends cannot be removed)."""
    if name in BUILTIN:
        raise ValueError(f"{name!r} is a built-in backend")
    return _BACKENDS.pop(name)


def get_backend(name: str) -> Backend:
    """The registered backend called ``name`` (``ValueError`` listing the names if there is none)."""
    try:
        return _BACKENDS[name]
    except KeyError:
        raise ValueError(f"unknown backend {name!r}; registered: {', '.join(_BACKENDS)}") from None


def backends(family: Optional[str] = None, available: Optional[bool] = None) -> list:
    """Names of the registered backends, optionally of one family and/or only (un)available ones."""
    out = []
    for name, b in _BACKENDS.items():
        if family is not None and b.family != family:
            continue
        if available is not None and b.available() != available:
            continue
        out.append(name)
    return out


def _validate(name: str) -> str:
    if name != "auto":
        get_backend(name)
    return name


def set_backend(name: str = "auto", *, strict: bool = False) -> None:
    """Select the backend for this process (``"auto"`` restores automatic selection).

    :func:`use_backend` overrides it inside a ``with`` block. ``strict=True`` raises instead of
    falling back when the backend cannot run an operation.
    """
    global _default
    _default = (_validate(name), bool(strict))


@contextlib.contextmanager
def use_backend(name: str, *, strict: bool = False) -> Iterator[Backend]:
    """``with use_backend("numba"):`` selects a backend for the block (this thread or task only)."""
    token = _context.set((_validate(name), bool(strict)))
    try:
        yield _BACKENDS.get(name)  # type: ignore[misc]
    finally:
        _context.reset(token)


def current_backend() -> tuple:
    """``(name, strict)`` of the selection in effect here."""
    return _context.get() or _default


def last_dispatch() -> Optional[Dispatch]:
    """The :class:`Dispatch` record of the last operation run in this thread."""
    return getattr(_local, "last", None)


def _warn_once(key: tuple, message: str) -> None:
    with _warn_lock:
        if key in _warned:
            return
        _warned.add(key)
    warnings.warn(message, NumericFallbackWarning, stacklevel=4)


def resolve_family(arrays: tuple, requested: str) -> str:
    """The family an operation runs in: the inputs' family, or the requested backend's for inputs
    without one (random numbers, plain Python lists)."""
    family = family_of(*arrays)
    if family in ("axyvora", "xarray"):
        raise BackendMismatch(
            f"{family} objects are not computed on directly here: pass "
            + ("tensor.numpy() (shares memory)" if family == "axyvora" else "the DataArray's .data")
            + ", or use axyvora.numeric.labeled for labelled arrays")
    if family is None:
        family = "numpy" if requested == "auto" else get_backend(requested).family
    return family


def dispatch(op: str, arrays: tuple, run: Callable[[Backend], Any], *, backend: Optional[str] = None,
             args: tuple = (), kwargs: Optional[dict] = None) -> Any:
    """Run ``run(backend)`` on the backend chosen for ``op`` on ``arrays``; see the module docstring.

    ``args``/``kwargs`` are what :meth:`Backend.check` sees to accept or decline.
    """
    if backend is not None:
        requested, strict = _validate(backend), current_backend()[1]
    else:
        requested, strict = current_backend()
    kwargs = kwargs or {}
    family = resolve_family(arrays, requested)
    auto = requested == "auto"
    if auto:
        candidates = AUTO.get((family, op), (BASE[family],))
    else:
        chosen = get_backend(requested)
        if chosen.family != family:
            raise BackendMismatch(
                f"the {requested} backend computes on {chosen.family} arrays but got {family} arrays; convert "
                f"them explicitly first: axyvora.numeric.to_backend(x, {requested!r})")
        candidates = (requested,) if strict or requested == BASE[family] else (requested, BASE[family])
    skipped = []
    for i, name in enumerate(candidates):
        b = _BACKENDS.get(name)
        last = i == len(candidates) - 1
        if b is None:
            skipped.append((name, "not registered"))
            continue
        reason = b.unavailable_reason()
        if reason is None:
            reason = b.check(op, args, kwargs, auto)
        if reason is not None:
            skipped.append((name, reason))
            if not auto and name == requested:
                if strict:
                    error = BackendUnavailable if not b.available() else UnsupportedOperation
                    raise error(reason)
                _warn_once((name, op, reason), f"{reason}; {op} ran on {BASE[family]} instead")
            continue
        start = time.perf_counter()
        try:
            result = run(b)
        except (BackendMismatch, UnsupportedOperation):
            raise
        except Exception as e:  # noqa: BLE001 - an accelerator failing at run time falls back
            if last or strict or name == BASE[family]:
                raise
            message = f"{name} failed on {op} ({type(e).__name__}: {e})"
            skipped.append((name, message))
            _warn_once((name, op, type(e).__name__), f"{message}; falling back")
            continue
        _local.last = Dispatch(op, name, requested, family, tuple(skipped), time.perf_counter() - start)
        return result
    detail = "; ".join(f"{n}: {r}" for n, r in skipped)
    if any(n in _BACKENDS and _BACKENDS[n].available() for n, _ in skipped):
        raise UnsupportedOperation(f"no backend runs {op} on these {family} arrays ({detail})")
    raise BackendUnavailable(f"no backend can run {op} on {family} arrays ({detail})")
