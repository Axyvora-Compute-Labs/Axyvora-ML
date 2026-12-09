"""Explicit conversion between array families, and the array namespace of an array.

Every conversion is requested by name; nothing here runs implicitly. ``copy`` follows the array-API
``asarray`` convention:

* ``copy=None`` (default): share memory when the two libraries can (NumPy <-> JAX on the CPU through
  DLPack, NumPy -> Dask, NumPy <-> Axyvora tensors), copy otherwise;
* ``copy=True``: the result never shares memory with the input;
* ``copy=False``: raise :class:`ConversionError` rather than copy (host <-> GPU always copies).

A result that shares memory with its input sees later writes to that input: when the input will
change, pass ``copy=True``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._base import BackendMismatch, ConversionError
from ._detect import backend_of, family_of
from ._registry import get_backend

__all__ = ["to_backend", "to_numpy", "array_namespace"]

_TARGETS = ("numpy", "cupy", "jax", "dask", "axyvora")


def _target_family(backend: str) -> str:
    if backend == "axyvora":
        return "axyvora"
    return get_backend(backend).family


def _from_tensor(x: Any, copy: Optional[bool]) -> np.ndarray:
    data = x.detach().numpy() if getattr(x, "requires_grad", False) else x.numpy()
    if not isinstance(data, np.ndarray):  # pragma: no cover - a tensor on a CUDA device
        if copy is False:
            raise ConversionError("a CUDA tensor cannot reach host memory without a copy")
        return np.asarray(data.get())
    return data.copy() if copy else data


def _to_host(x: Any, family: str, copy: Optional[bool]) -> np.ndarray:
    """``x`` as a NumPy array, by the rules of its family."""
    if family == "numpy":
        return np.array(x, copy=True) if copy else np.asarray(x)
    if family == "axyvora":
        return _from_tensor(x, copy)
    return get_backend(family).to_numpy(x, copy)


def to_backend(x: Any, backend: str, *, device: Any = None, dtype: Any = None, copy: Optional[bool] = None,
               chunks: Any = "auto") -> Any:
    """Convert ``x`` to the array type of ``backend`` (``"numpy"``, ``"cupy"``, ``"jax"``, ``"dask"``,
    ``"axyvora"``, or an accelerator name, which means its family).

    ``device`` picks the device (``"cuda:1"``, a JAX device), ``dtype`` casts explicitly, ``chunks``
    applies to Dask. JAX with 64-bit types disabled (its default) refuses float64/int64/complex128
    input rather than rounding it: pass ``dtype=np.float32`` or enable 64-bit mode with
    ``axyvora.numeric.jax_backend.enable_x64()``.

    >>> y = to_backend(np.arange(3.0), "numpy", dtype=np.float32)
    """
    if backend not in _TARGETS:
        target = _target_family(backend)
    else:
        target = backend
    source = backend_of(x)
    if source == "xarray":
        return x.copy(data=to_backend(x.data, backend, device=device, dtype=dtype, copy=copy, chunks=chunks))
    if source is None:  # Python numbers, lists: a new array anyway
        x, source, copy = np.asarray(x, dtype=dtype), "numpy", None if copy is None else False
        dtype = None
    if target == "axyvora" and source == "axyvora":
        t = x.detach().clone() if copy else x
        return t.astype(dtype) if dtype is not None and t.dtype != np.dtype(dtype) else t
    if target != "numpy" and target != "axyvora" and source == target:
        return get_backend(target).convert(x, device=device, dtype=dtype, copy=copy, chunks=chunks)
    if {source, target} == {"cupy", "jax"}:  # pragma: no cover - needs a CUDA GPU
        return get_backend(target).from_dlpack(x, device=device, dtype=dtype, copy=copy)
    # through host memory: copy at most once, and only when the input's memory would otherwise be shared
    host = _to_host(x, source, False if copy is False else None)
    shares = source in ("numpy", "axyvora") or (source == "jax" and get_backend("jax").on_cpu(x))
    step = True if (copy and shares) else (False if copy is False else None)
    if target == "numpy":
        if dtype is not None and host.dtype != np.dtype(dtype):
            if copy is False:
                raise ConversionError(f"casting {host.dtype} to {np.dtype(dtype)} needs a copy")
            return host.astype(dtype)
        return np.array(host, copy=True) if step else host
    if target == "axyvora":
        import axyvora as ax

        return (ax.tensor if step else ax.as_tensor)(host, dtype=dtype, device=device)
    return get_backend(target).from_numpy(host, device=device, dtype=dtype, copy=step, chunks=chunks)


def to_numpy(x: Any, *, dtype: Any = None, copy: Optional[bool] = None) -> np.ndarray:
    """``to_backend(x, "numpy")``: bring any supported array to host memory as a NumPy array.

    Dask arrays are computed; JAX arrays on the CPU are returned as read-only views (JAX arrays are
    immutable) unless ``copy=True``.
    """
    return to_backend(x, "numpy", dtype=dtype, copy=copy)


def array_namespace(*arrays: Any) -> Any:
    """The NumPy-compatible module for these arrays: ``numpy``, ``cupy``, ``jax.numpy``,
    ``dask.array``, or ``axyvora`` for tensors (whose operations are differentiable).

    Write a function once against ``xp = array_namespace(x)`` and it runs on every backend,
    including under :func:`axyvora.numeric.grad`::

        def energy(x):
            xp = array_namespace(x)
            return xp.sum(xp.tanh(x) ** 2)
    """
    family = family_of(*arrays)
    if family in (None, "numpy"):
        return np
    if family == "axyvora":
        import axyvora

        return axyvora
    if family == "xarray":
        raise BackendMismatch("xarray objects have no array namespace: use the DataArray's methods or its .data")
    return get_backend(family).namespace()
