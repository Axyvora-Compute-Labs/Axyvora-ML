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
safetensors files load as float32.

AMD GPUs run through CuPy's ROCm build (``cupy-rocm-*`` wheels), which exposes the same API.
:func:`platform` reports which stack is active (CUDA or ROCm/HIP). It also reports GPUs that
the system has but no usable backend can reach, such as AMD GPUs without a ROCm CuPy, or
Apple-silicon GPUs, which Axyvora does not run on. The ROCm path has not been run on AMD
hardware in this project's CI.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from .. import backend as _backend

__all__ = ["GPUUnavailableError", "is_available", "device_count", "get_device_name", "get_device_properties",
           "synchronize", "memory_allocated", "memory_reserved", "max_memory_allocated", "reset_peak_memory_stats",
           "empty_cache", "set_memory_limit", "memory_summary", "time_kernel", "platform", "utilization"]


class GPUUnavailableError(RuntimeError):
    """Raised by GPU functions when no CUDA device / CuPy installation is present."""


def _cp() -> Any:
    cp = _backend._load_cupy()
    if cp is None:
        raise GPUUnavailableError("no CUDA GPU available (needs an NVIDIA GPU and `pip install \"axyvora-ml[cuda]\"`)")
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


def _exists(path: str) -> bool:
    import os

    return os.path.exists(path)


def platform() -> dict:
    """Which GPU stack is usable here, and which GPUs the system has.

    Returns ``{"backend": "cuda" | "rocm" | None, "devices": int, "runtime_version": int | None,
    "detected": [...]}``. ``backend`` is the stack Axyvora will use (CuPy built for CUDA, or for
    ROCm/HIP). ``detected`` lists vendor stacks found on the system even when no backend can use
    them: ``"nvidia"`` (driver), ``"amd-rocm"`` (``/opt/rocm`` or the ``kfd`` device) and
    ``"apple-metal"``.
    """
    import platform as _pf
    import shutil

    detected = []
    if _exists("/proc/driver/nvidia") or shutil.which("nvidia-smi"):
        detected.append("nvidia")
    if _exists("/opt/rocm") or _exists("/dev/kfd") or shutil.which("rocm-smi"):
        detected.append("amd-rocm")
    if _pf.system() == "Darwin" and _pf.machine() == "arm64":
        detected.append("apple-metal")
    info: dict = {"backend": None, "devices": 0, "runtime_version": None, "detected": detected}
    if not is_available():
        return info
    cp = _cp()  # pragma: no cover - needs a GPU
    rt = cp.cuda.runtime  # pragma: no cover
    info["backend"] = "rocm" if getattr(rt, "is_hip", False) else "cuda"  # pragma: no cover
    info["devices"] = int(rt.getDeviceCount())  # pragma: no cover
    info["runtime_version"] = int(rt.runtimeGetVersion())  # pragma: no cover
    return info  # pragma: no cover


def utilization() -> list:
    """Live per-GPU utilisation from NVIDIA's NVML (needs ``pynvml``); ``[]`` when unavailable.

    Each entry: ``index``, ``name``, ``gpu_percent`` and ``memory_percent`` (busy time over the
    last sample period), ``memory_used`` / ``memory_total`` (bytes), ``temperature_c`` and
    ``power_w`` (``None`` where the device does not report it). It works without CuPy, so a
    monitoring process can watch GPUs used by another process.
    """
    try:
        import pynvml  # type: ignore
    except ImportError:
        return []
    try:
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001 - no driver / no NVIDIA GPU
        return []
    out = []  # pragma: no cover - needs an NVIDIA GPU
    for i in range(pynvml.nvmlDeviceGetCount()):  # pragma: no cover
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        rates = pynvml.nvmlDeviceGetUtilizationRates(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        name = pynvml.nvmlDeviceGetName(h)
        entry = {"index": i, "name": name.decode() if isinstance(name, bytes) else str(name),
                 "gpu_percent": int(rates.gpu), "memory_percent": int(rates.memory),
                 "memory_used": int(mem.used), "memory_total": int(mem.total), "temperature_c": None, "power_w": None}
        try:
            entry["temperature_c"] = int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:  # noqa: BLE001 - not reported by every device
            pass
        try:
            entry["power_w"] = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
        except Exception:  # noqa: BLE001
            pass
        out.append(entry)
    return out  # pragma: no cover
