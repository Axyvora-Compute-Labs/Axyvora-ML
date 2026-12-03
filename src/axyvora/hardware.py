"""Hardware-aware scheduling: know the machine, then choose devices, threads and batch sizes by measurement.

::

    ax.hardware.inventory()                       # CPU, cores, memory, BLAS, GPUs
    ax.hardware.set_num_threads(4)                # BLAS / OpenMP threads (threadpoolctl if installed)
    plan = ax.hardware.plan_batch_size(session.run, lambda n: x[:1].repeat(n, 0), latency_budget_ms=20)
    plan.batch_size, plan.throughput              # the largest-throughput batch within the latency budget
    dev = ax.hardware.choose_device(model, x)     # fastest measured device for this model ("cpu" / "cuda")
    ax.hardware.best_num_threads(fn, candidates=(1, 2, 4, 8))

Decisions are made from wall-clock measurements on the actual workload, not from
specifications: BLAS libraries, thermal limits and core types (performance vs efficiency) make
predictions unreliable. Thread control needs ``threadpoolctl`` (``pip install threadpoolctl``);
without it :func:`set_num_threads` only sets the environment variables, which affect BLAS
libraries loaded later (reported in the returned dict).
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

__all__ = ["inventory", "set_num_threads", "get_num_threads", "best_num_threads", "plan_batch_size", "BatchPlan",
           "choose_device", "measure"]

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS")


def _sysctl(key: str) -> Optional[str]:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=2).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _blas() -> dict:
    info: dict[str, Any] = {}
    try:
        cfg = np.show_config(mode="dicts")  # NumPy >= 1.25
        blas = cfg.get("Build Dependencies", {}).get("blas", {})
        info = {"name": blas.get("name"), "version": blas.get("version")}
    except TypeError:  # older NumPy
        info = {"name": "unknown"}
    try:
        from threadpoolctl import threadpool_info  # type: ignore

        pools = threadpool_info()
        info["threads"] = {p.get("internal_api"): p.get("num_threads") for p in pools}
    except ImportError:
        info["threads"] = {k: os.environ[k] for k in _THREAD_VARS if k in os.environ} or "unknown (no threadpoolctl)"
    return info


def inventory() -> dict:
    """What this machine has: CPU, cores, memory, BLAS library and GPUs."""
    sysname = platform.system()
    cpu = platform.processor() or platform.machine()
    physical = performance = None
    mem = None
    if sysname == "Darwin":
        cpu = _sysctl("machdep.cpu.brand_string") or cpu
        physical = _sysctl("hw.physicalcpu")
        performance = _sysctl("hw.perflevel0.physicalcpu")
        mem = _sysctl("hw.memsize")
    elif sysname == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        cpu = line.split(":", 1)[1].strip()
                        break
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        mem = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
    gpus = []
    from . import backend

    if backend.is_cuda_available():  # pragma: no cover - needs a GPU
        from . import gpu

        gpus = [gpu.get_device_properties(i) for i in range(gpu.device_count())]
    try:
        usable = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except AttributeError:
        usable = os.cpu_count()
    return {
        "system": f"{sysname} {platform.release()}", "machine": platform.machine(), "cpu": cpu,
        "logical_cores": os.cpu_count(), "usable_cores": usable,
        "physical_cores": int(physical) if physical else None,
        "performance_cores": int(performance) if performance else None,
        "memory_bytes": int(mem) if mem else None, "python": platform.python_version(), "numpy": np.__version__,
        "blas": _blas(), "gpus": gpus,
    }


def set_num_threads(n: int) -> dict:
    """Limit BLAS / OpenMP threads to ``n``; returns what was changed (see module docstring)."""
    n = max(1, int(n))
    for k in _THREAD_VARS:
        os.environ[k] = str(n)
    try:
        from threadpoolctl import threadpool_limits  # type: ignore

        threadpool_limits(n)
        return {"threads": n, "method": "threadpoolctl"}
    except ImportError:
        return {"threads": n, "method": "environment variables (effective for libraries loaded afterwards)"}


def get_num_threads() -> Optional[int]:
    try:
        from threadpoolctl import threadpool_info  # type: ignore

        return max((p.get("num_threads") or 0) for p in threadpool_info()) or None
    except ImportError:
        v = os.environ.get("OMP_NUM_THREADS")
        return int(v) if v else None


def measure(fn: Callable[[], Any], warmup: int = 2, repeat: int = 5, min_time: float = 0.0) -> float:
    """Median wall-clock seconds of ``fn()`` (after ``warmup`` calls; at least ``repeat`` runs)."""
    for _ in range(warmup):
        fn()
    times: list[float] = []
    t_end = time.perf_counter() + min_time
    while len(times) < repeat or time.perf_counter() < t_end:
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def best_num_threads(fn: Callable[[], Any], candidates: Optional[Sequence[int]] = None, apply: bool = True,
                     repeat: int = 5) -> dict:
    """Time ``fn`` with each thread count; set (``apply``) and return the fastest. Needs threadpoolctl."""
    try:
        from threadpoolctl import threadpool_limits  # type: ignore
    except ImportError as e:
        raise ImportError("best_num_threads needs threadpoolctl (pip install threadpoolctl)") from e
    cores = os.cpu_count() or 1
    cands = sorted({c for c in (candidates or (1, 2, 4, 8, 16, cores)) if 1 <= c <= cores})
    times = {}
    for c in cands:
        with threadpool_limits(c):
            times[c] = measure(fn, repeat=repeat)
    best = min(times, key=times.get)
    if apply:
        set_num_threads(best)
    return {"best": best, "seconds": times}


@dataclass
class BatchPlan:
    batch_size: int
    latency_ms: float
    throughput: float  # items per second
    table: dict = field(default_factory=dict)  # batch size -> (latency ms, items/s)

    def __repr__(self) -> str:
        return (f"BatchPlan(batch_size={self.batch_size}, latency={self.latency_ms:.2f} ms, "
                f"throughput={self.throughput:.0f}/s)")


def plan_batch_size(fn: Callable[[Any], Any], make_batch: Callable[[int], Any], latency_budget_ms: float,
                    sizes: Optional[Sequence[int]] = None, repeat: int = 5) -> BatchPlan:
    """The batch size with the highest measured throughput whose latency stays within the budget.

    ``fn(batch)`` runs one batch; ``make_batch(n)`` builds a batch of ``n`` items. Sizes double
    from 1 until the latency exceeds the budget (or up to ``sizes``). Use the result for a
    serving micro-batcher's ``max_batch_size``.
    """
    candidates = list(sizes) if sizes is not None else [2 ** i for i in range(0, 13)]
    table: dict[int, tuple[float, float]] = {}
    for n in candidates:
        batch = make_batch(n)
        lat = measure(lambda b=batch: fn(b), repeat=repeat) * 1000
        table[n] = (lat, n / (lat / 1000))
        if sizes is None and lat > latency_budget_ms:
            break
    ok = {n: v for n, v in table.items() if v[0] <= latency_budget_ms}
    if not ok:
        n = min(table)
        return BatchPlan(n, table[n][0], table[n][1], table)
    n = max(ok, key=lambda k: ok[k][1])
    return BatchPlan(n, ok[n][0], ok[n][1], table)


def choose_device(model: Any, example: Any, candidates: Optional[Sequence[str]] = None, repeat: int = 5) -> dict:
    """Run ``model(example)`` on each available device and return the fastest with the timings.

    ``candidates`` default to ``["cpu"]`` plus ``"cuda"`` when a GPU is available. The model is
    moved back to its original device afterwards; move it to ``result["device"]`` yourself.
    """
    from . import backend
    from ._state import no_grad
    from ._tensor import Tensor, _make

    devs = list(candidates) if candidates is not None else (["cpu", "cuda"] if backend.is_cuda_available()
                                                            else ["cpu"])
    x = example if isinstance(example, Tensor) else _make(np.asarray(example))
    original = None
    params = list(model.parameters()) if hasattr(model, "parameters") else []
    if params:
        original = str(params[0].device)
    times = {}
    try:
        for d in devs:
            if hasattr(model, "to"):
                model.to(d)
            xd = x.to(d)

            def run(xd: Any = xd, d: str = d) -> Any:
                with no_grad():
                    out = model(xd)
                if d.startswith("cuda"):  # pragma: no cover - needs a GPU
                    from . import gpu

                    gpu.synchronize()
                return out

            times[d] = measure(run, repeat=repeat)
    finally:
        if original is not None and hasattr(model, "to"):
            model.to(original)
    best = min(times, key=times.get)
    return {"device": best, "seconds": times}
