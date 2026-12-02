"""GPU (CUDA via CuPy) device and memory management.

Axyvora's GPU backend runs every primitive through CuPy when tensors live on a
``cuda`` device (``x.to("cuda")``, ``model.to("cuda")``). This module adds the
runtime controls around it::

    from axyvora import gpu

    if gpu.is_available():
        print(gpu.device_count(), gpu.get_device_name(0))
        y = model.to("cuda")(x.to("cuda"))
        gpu.synchronize()
        print(gpu.memory_summary())
        gpu.empty_cache()

Requirements: an NVIDIA GPU and ``pip install "axyvora-ml[cuda]"`` (CuPy for
CUDA 12). Without them every function below either reports "unavailable"
(:func:`is_available`, :func:`device_count`) or raises :class:`GPUUnavailableError`.

Hardware notes: float16 runs natively on CUDA GPUs; bfloat16 *compute* is not
available because NumPy and CuPy have no bfloat16 array dtype — use
:func:`axyvora.dtypes.round_to_bfloat16` to simulate its precision, and bfloat16
safetensors files load as float32. Apple-silicon / AMD GPUs are not supported.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from .. import backend as _backend

__all__ = ["GPUUnavailableError", "is_available", "device_count", "get_device_name", "get_device_properties",
           "synchronize", "memory_allocated", "memory_reserved", "max_memory_allocated", "reset_peak_memory_stats",
           "empty_cache", "set_memory_limit", "memory_summary", "time_kernel"]


class GPUUnavailableError(RuntimeError):
    """Raised by GPU functions when no CUDA device / CuPy installation is present."""


def _cp() -> Any:
    cp = _backend._load_cupy()
    if cp is None:
        raise GPUUnavailableError("no CUDA GPU available (needs an NVIDIA GPU and `pip install axyvora-ml[cuda]`)")
    return cp


def is_available() -> bool:
    return _backend.is_cuda_available()


def device_count() -> int:
    if not is_available():
        return 0
    return int(_cp().cuda.runtime.getDeviceCount())


def get_device_properties(index: int = 0) -> dict:
    """Name, compute capability, total memory and multiprocessor count of a device."""
    cp = _cp()
    props = cp.cuda.runtime.getDeviceProperties(index)
    name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    return {"name": name, "compute_capability": f"{props['major']}.{props['minor']}",
            "total_memory": int(props["totalGlobalMem"]), "multiprocessors": int(props["multiProcessorCount"]),
            "fp16": True, "bf16_compute": False}


def get_device_name(index: int = 0) -> str:
    return get_device_properties(index)["name"]


def synchronize(index: Optional[int] = None) -> None:
    """Wait for all kernels on the device (all devices' current stream when ``index`` is None)."""
    cp = _cp()
    if index is None:
        cp.cuda.get_current_stream().synchronize()
    else:
        with cp.cuda.Device(index):
            cp.cuda.Device(index).synchronize()


_peak = 0


def memory_allocated() -> int:
    """Bytes currently held by live arrays in CuPy's default memory pool."""
    global _peak
    used = int(_cp().get_default_memory_pool().used_bytes())
    _peak = max(_peak, used)
    return used


def memory_reserved() -> int:
    """Bytes held by the memory pool (live arrays + cached free blocks)."""
    return int(_cp().get_default_memory_pool().total_bytes())


def max_memory_allocated() -> int:
    """Peak of :func:`memory_allocated` observed since the last reset (sampled when queried)."""
    memory_allocated()
    return _peak


def reset_peak_memory_stats() -> None:
    global _peak
    _peak = memory_allocated()


def empty_cache() -> None:
    """Return cached, unused blocks of the device and pinned-memory pools to the driver."""
    cp = _cp()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def set_memory_limit(nbytes: Optional[int] = None, fraction: Optional[float] = None) -> None:
    """Cap the memory pool (bytes, or a fraction of device memory); allocations beyond it raise OutOfMemory."""
    cp = _cp()
    pool = cp.get_default_memory_pool()
    if fraction is not None:
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        pool.set_limit(fraction=fraction)
    else:
        pool.set_limit(size=int(nbytes or 0))


def memory_summary() -> str:
    alloc, reserved = memory_allocated(), memory_reserved()
    return (f"GPU memory: allocated {alloc / 2**20:.1f} MiB, reserved {reserved / 2**20:.1f} MiB, "
            f"peak {_peak / 2**20:.1f} MiB")


def time_kernel(fn: Callable[[], Any], warmup: int = 3, iters: int = 20) -> float:
    """Median milliseconds of ``fn`` on the GPU, measured with CUDA events (excludes host overhead)."""
    cp = _cp()
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        start, end = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(cp.cuda.get_elapsed_time(start, end))
    times.sort()
    return float(times[len(times) // 2])
