"""What an array is, what this machine has: array-family detection, devices and memory.

Detection never imports an optional library: an array's family is read from its type's module, so
``backend_of(x)`` is cheap even when JAX or Dask are installed but not yet imported.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from typing import Any, Optional

import numpy as np

from ._base import BackendMismatch

__all__ = ["backend_of", "family_of", "host_memory", "memory_info"]

_MODULE_FAMILY = {"numpy": "numpy", "cupy": "cupy", "cupyx": "cupy", "jax": "jax", "jaxlib": "jax",
                  "dask": "dask", "axyvora": "axyvora", "xarray": "xarray"}
_SCALARS = (bool, int, float, complex)


def backend_of(x: Any) -> Optional[str]:
    """The array family of ``x``: ``"numpy"``, ``"cupy"``, ``"jax"``, ``"dask"``, ``"axyvora"`` (a
    :class:`~axyvora.Tensor`) or ``"xarray"``; ``None`` for Python numbers, lists and tuples, which
    take the family of the arrays they are used with.

    >>> backend_of(np.ones(3)), backend_of(2.0)
    ('numpy', None)
    """
    if isinstance(x, (np.ndarray, np.generic)):
        return "numpy"
    if x is None or isinstance(x, _SCALARS) or isinstance(x, (list, tuple)):
        return None
    family = _MODULE_FAMILY.get(type(x).__module__.partition(".")[0])
    if family is not None:
        return family
    for base in type(x).__mro__[1:-1]:  # subclasses of known array types defined in other packages
        family = _MODULE_FAMILY.get(base.__module__.partition(".")[0])
        if family is not None:
            return family
    if hasattr(x, "__array__") or hasattr(x, "__array_interface__"):
        return None  # array-likes such as pandas objects: NumPy reads them as it always does
    raise BackendMismatch(f"{type(x).__module__}.{type(x).__name__} is not an array type axyvora.numeric knows "
                          "(NumPy, CuPy, JAX, Dask, xarray or an Axyvora Tensor)")


def family_of(*arrays: Any) -> Optional[str]:
    """The one family shared by ``arrays`` (Python numbers and lists adapt; NumPy arrays may join Dask
    arrays, which are made of NumPy blocks). Mixing anything else raises :class:`BackendMismatch`."""
    found: set = set()
    for a in arrays:
        f = backend_of(a)
        if f is not None:
            found.add(f)
    if len(found) <= 1:
        return next(iter(found), None)
    if found == {"numpy", "dask"}:
        return "dask"
    raise BackendMismatch(f"arrays from different backends were mixed: {', '.join(sorted(found))}. Nothing is "
                          "converted implicitly; convert explicitly with axyvora.numeric.to_backend(x, name)")


# -- memory ----------------------------------------------------------------------------------------- #
def _vm_stat() -> Optional[int]:
    try:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    page = re.search(r"page size of (\d+) bytes", text)
    pages = dict(re.findall(r"^Pages (free|inactive):\s+(\d+)\.", text, flags=re.M))
    if not page or len(pages) < 2:
        return None
    return (int(pages["free"]) + int(pages["inactive"])) * int(page.group(1))


def _windows_memory() -> Optional[tuple]:  # pragma: no cover - Windows only
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def host_memory(use_psutil: bool = True) -> dict:
    """``{"total", "available", "source"}`` in bytes for this machine's RAM.

    Uses psutil when it is installed, otherwise the operating system directly: ``/proc/meminfo``
    (Linux), ``sysctl``/``vm_stat`` (macOS) or ``GlobalMemoryStatusEx`` (Windows). ``available`` is
    what can be allocated without swapping, as psutil defines it; ``None`` where it cannot be read.
    """
    if use_psutil:
        try:
            import psutil  # type: ignore

            vm = psutil.virtual_memory()
            return {"total": int(vm.total), "available": int(vm.available), "source": "psutil"}
        except ImportError:
            pass
    total = available = None
    source = sys.platform
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                info = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in f if line.split()[1:2]}
            total, available = info.get("MemTotal"), info.get("MemAvailable", info.get("MemFree"))
            source = "/proc/meminfo"
        except (OSError, ValueError, IndexError):
            pass
    elif sys.platform == "darwin":
        from ..hardware import _sysctl

        mem = _sysctl("hw.memsize")
        total = int(mem) if mem and mem.isdigit() else None
        available = _vm_stat()
        source = "sysctl+vm_stat"
    elif sys.platform == "win32":  # pragma: no cover - Windows only
        got = _windows_memory()
        if got:
            total, available = got
            source = "GlobalMemoryStatusEx"
    if total is None:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            source = "sysconf"
        except (ValueError, OSError, AttributeError):
            pass
    return {"total": total, "available": available, "source": source}


def memory_info() -> dict:
    """Host RAM and, when CuPy sees CUDA devices, free/total memory of each GPU.

    ``{"host": {...}, "gpus": [{"id", "name", "free", "total"}, ...]}`` (bytes).
    """
    from ._registry import get_backend

    gpus = []
    cupy = get_backend("cupy")
    if cupy.available():  # pragma: no cover - needs a CUDA GPU
        gpus = [{k: d[k] for k in ("id", "name", "free", "total")} for d in cupy.devices()]
    return {"host": host_memory(), "gpus": gpus}


def cpu_name() -> str:
    """The processor's marketing name where the OS reports it."""
    name = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        from ..hardware import _sysctl

        name = _sysctl("machdep.cpu.brand_string") or name
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return name
