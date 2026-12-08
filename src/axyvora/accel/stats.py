"""Timing methodology shared by the benchmark harness and ``optimize(backend="auto")``.

One measurement = warm-up calls (not recorded), then ``rounds`` rounds of ``n`` calls, where
``n`` is calibrated so all rounds together last about ``min_time`` seconds. Every call is timed
on its own (``perf_counter_ns``, after the backend's ``sync``; GPU backends can time with
device events instead), which gives latency percentiles; the per-round means give the
round-to-round spread (mean ± std) that shows whether the machine was steady.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

__all__ = ["time_calls", "geomean", "summarize_ms"]


def _cpu_timer(fn: Callable[[], Any], sync: Optional[Callable[[], None]]) -> Callable[[], float]:
    perf = time.perf_counter_ns
    if sync is None:
        def once() -> float:
            t0 = perf()
            fn()
            return (perf() - t0) * 1e-9
    else:
        def once() -> float:
            t0 = perf()
            fn()
            sync()
            return (perf() - t0) * 1e-9
    return once


def summarize_ms(seconds: Sequence[float]) -> dict:
    """Percentiles, mean and std (in milliseconds) of per-call times in seconds."""
    ms = np.asarray(seconds, dtype=np.float64) * 1e3
    if ms.size == 0:
        return {"p50_ms": float("nan"), "p95_ms": float("nan"), "p99_ms": float("nan"), "mean_ms": float("nan"),
                "std_ms": float("nan"), "min_ms": float("nan")}
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return {"p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99), "mean_ms": float(ms.mean()),
            "std_ms": float(ms.std(ddof=1)) if ms.size > 1 else 0.0, "min_ms": float(ms.min())}


def time_calls(fn: Callable[[], Any], sync: Optional[Callable[[], None]] = None, *, min_time: float = 0.5,
               rounds: int = 5, warmup: int = 3, max_iters: int = 100_000,
               timer: Optional[Callable[[], float]] = None) -> dict:
    """Time ``fn`` (see the module docstring); ``timer`` (seconds of one call) overrides the CPU clock.

    Returns ``p50_ms``, ``p95_ms``, ``p99_ms``, ``mean_ms``, ``std_ms`` (over calls), ``min_ms``,
    ``round_mean_ms`` / ``round_std_ms`` (spread of the per-round means), ``iters`` and ``rounds``.
    """
    once = timer or _cpu_timer(fn, sync)
    for _ in range(max(0, warmup)):
        once()
    first = max(once(), 1e-7)
    rounds = max(1, int(rounds))
    per_round = int(min(max(1, math.ceil(min_time / rounds / first)), max(1, max_iters // rounds)))
    samples: list = []
    means = []
    for _ in range(rounds):
        r = [once() for _ in range(per_round)]
        samples.extend(r)
        means.append(sum(r) / len(r))
    out = summarize_ms(samples)
    m = np.asarray(means) * 1e3
    out.update({"round_mean_ms": float(m.mean()), "round_std_ms": float(m.std(ddof=1)) if m.size > 1 else 0.0,
                "iters": per_round * rounds, "rounds": rounds})
    return out


def geomean(values: Sequence[float]) -> float:
    """Geometric mean of the positive, finite values (``nan`` if there are none)."""
    v = [float(x) for x in values if x is not None and math.isfinite(x) and x > 0]
    return float(math.exp(sum(math.log(x) for x in v) / len(v))) if v else float("nan")
