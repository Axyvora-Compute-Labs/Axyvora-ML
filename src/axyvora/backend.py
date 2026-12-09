"""Array backends and devices.

Axyvora executes every primitive on an *array module* (``xp``) that follows the
NumPy API.  The CPU backend is NumPy and is always available.  A CUDA backend
backed by `CuPy <https://cupy.dev>`_ is picked up automatically when CuPy is
installed (``pip install "axyvora-ml[cuda]"``).

.. note::
   The CUDA backend has a CPU/GPU consistency test suite (``tests/test_gpu.py``)
   that runs on machines with an NVIDIA GPU and in the self-hosted ``GPU`` CI
   workflow; the hosted CI has no GPUs. See ``axyvora.gpu`` for device and
   memory management.
"""

from __future__ import annotations

from typing import Any, Union

import numpy as np

__all__ = [
    "Device",
    "DeviceLike",
    "device",
    "get_array_module",
    "array_module",
    "device_of",
    "to_device",
    "is_cuda_available",
    "ARRAY_TYPES",
]

_cupy: Any = None
_cupy_checked = False

#: Concrete array classes accepted as tensor storage. Extended lazily with
#: ``cupy.ndarray`` when the CUDA backend is first used.
ARRAY_TYPES: tuple = (np.ndarray,)


def _load_cupy() -> Any:
    global _cupy, _cupy_checked, ARRAY_TYPES
    if not _cupy_checked:
        _cupy_checked = True
        try:  # pragma: no cover - requires a GPU
            import cupy  # type: ignore

            cupy.cuda.runtime.getDeviceCount()
            _cupy = cupy
            ARRAY_TYPES = (np.ndarray, cupy.ndarray)
        except Exception:  # noqa: BLE001 - any failure means "no CUDA"
            _cupy = None
    return _cupy


def is_cuda_available() -> bool:
    """Return ``True`` if the experimental CuPy CUDA backend can be used."""
    return _load_cupy() is not None


class Device:
    """A compute device, e.g. ``Device("cpu")`` or ``Device("cuda:0")``."""

    __slots__ = ("type", "index")

    def __init__(self, spec: "DeviceLike" = "cpu") -> None:
        if isinstance(spec, Device):
            self.type, self.index = spec.type, spec.index
            return
        text = str(spec).strip().lower()
        index = 0
        if ":" in text:
            text, idx = text.split(":", 1)
            index = int(idx)
        if text not in ("cpu", "cuda", "gpu"):
            raise ValueError(f"Unknown device {spec!r}; expected 'cpu' or 'cuda[:N]'")
        self.type = "cuda" if text in ("cuda", "gpu") else "cpu"
        self.index = index if self.type == "cuda" else 0

    def __eq__(self, other: object) -> bool:
        try:
            other = Device(other)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return NotImplemented
        return self.type == other.type and self.index == other.index

    def __hash__(self) -> int:
        return hash((self.type, self.index))

    def __repr__(self) -> str:
        return f"device('{self}')"

    def __str__(self) -> str:
        return "cpu" if self.type == "cpu" else f"cuda:{self.index}"


DeviceLike = Union[str, Device]
device = Device
CPU = Device("cpu")


def get_array_module(dev: DeviceLike | None = None) -> Any:
    """Return the array module (``numpy`` or ``cupy``) for ``dev``."""
    if dev is None:
        return np
    d = Device(dev)
    if d.type == "cpu":
        return np
    cp = _load_cupy()
    if cp is None:
        raise RuntimeError(
            "CUDA device requested but CuPy is not available. "
            'Install it with `pip install "axyvora-ml[cuda]"` on a machine with an NVIDIA GPU.'
        )
    return cp


def array_module(arr: Any) -> Any:
    """Return the array module that owns ``arr``."""
    if type(arr) is np.ndarray or _cupy is None:
        return np
    if isinstance(arr, _cupy.ndarray):  # pragma: no cover - GPU only
        return _cupy
    return np


def device_of(arr: Any) -> Device:
    """Return the :class:`Device` an array lives on."""
    if _cupy is not None and isinstance(arr, _cupy.ndarray):  # pragma: no cover
        return Device(f"cuda:{arr.device.id}")
    return CPU


def to_device(arr: Any, dev: DeviceLike) -> Any:
    """Move an array to ``dev`` (no copy if it is already there)."""
    d = Device(dev)
    if d.type == "cpu":
        if _cupy is not None and isinstance(arr, _cupy.ndarray):  # pragma: no cover
            return _cupy.asnumpy(arr)
        return np.asarray(arr)
    cp = get_array_module(d)  # pragma: no cover - GPU only
    with cp.cuda.Device(d.index):  # pragma: no cover
        return cp.asarray(arr)
