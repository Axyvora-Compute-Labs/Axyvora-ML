"""Timing statistics, environment capture and report formatting shared by the benchmark scripts.

Nothing here imports Axyvora: ``run_benchmarks.py --src DIR`` must be able to point the workloads at
another source tree (that is how ``compare.py --ab`` times two versions of the code side by side).
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

#: metric-name suffixes and whether a larger value is better
HIGHER_IS_BETTER = ("_per_s", "_rps", "_tokens_s", "_accuracy", "_auc", "_f1", "_r2", "_speedup", "_score")
LOWER_IS_BETTER = ("_ms", "_us", "_s", "_mb", "_kb", "_error", "_mae", "_mase", "_loss")


@dataclass
class Stats:
    """Distribution of per-call wall times, in milliseconds."""

    median_ms: float
    mean_ms: float
    p10_ms: float
    p90_ms: float
    min_ms: float
    iqr_ms: float
    n: int

    @property
    def rel_spread(self) -> float:
        """Interquartile range relative to the median: a per-measurement noise estimate."""
        return self.iqr_ms / self.median_ms if self.median_ms > 0 else 0.0

    def to_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _quantile(sorted_vals: list, q: float) -> float:
    if not sorted_vals:
        return float("nan")
    pos = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summarize(times_s: list) -> Stats:
    ms = sorted(t * 1e3 for t in times_s)
    return Stats(median_ms=statistics.median(ms), mean_ms=statistics.fmean(ms), p10_ms=_quantile(ms, 0.1),
                 p90_ms=_quantile(ms, 0.9), min_ms=ms[0], iqr_ms=_quantile(ms, 0.75) - _quantile(ms, 0.25),
                 n=len(ms))


def measure(fn: Callable[[], Any], *, warmup: int = 3, min_time: float = 1.0, min_iters: int = 5,
            max_iters: int = 2000) -> Stats:
    """Time ``fn()`` call by call: ``warmup`` untimed calls, then at least ``min_iters`` calls and at
    least ``min_time`` seconds (capped at ``max_iters`` calls). The median is robust to the
    occasional slow call caused by other processes; ``iqr_ms`` says how noisy the machine was."""
    for _ in range(warmup):
        fn()
    times: list = []
    start = time.perf_counter()
    while len(times) < max_iters and (len(times) < min_iters or time.perf_counter() - start < min_time):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return summarize(times)


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #
def _run(cmd: list, cwd: Optional[str] = None) -> Optional[str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, cwd=cwd)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _blas() -> Optional[str]:
    try:
        import numpy as np

        cfg = np.show_config(mode="dicts")  # NumPy >= 1.26
        blas = cfg.get("Build Dependencies", {}).get("blas", {})
        return " ".join(str(blas.get(k)) for k in ("name", "version") if blas.get(k) not in (None, "unknown")) or None
    except Exception:  # noqa: BLE001 - older NumPy: not worth guessing
        return None


def _low_power_mode() -> Optional[bool]:
    if sys.platform != "darwin":
        return None
    out = _run(["pmset", "-g"])
    if out is None:
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "lowpowermode":
            return parts[1] == "1"
    return None


def _version(module: str) -> Optional[str]:
    try:
        mod = __import__(module)
    except Exception:  # noqa: BLE001 - optional packages
        return None
    return getattr(mod, "__version__", "installed")


def environment(repo: Optional[str] = None) -> dict:
    """What a reader needs to interpret the numbers, plus warnings when the machine was busy."""
    import numpy as np

    cpus = os.cpu_count() or 1
    try:
        load1, load5, _ = os.getloadavg()
    except (OSError, AttributeError):  # Windows
        load1 = load5 = None
    env = {
        "python": platform.python_version(), "numpy": np.__version__, "blas": _blas(),
        "machine": platform.machine(), "platform": platform.platform(), "processor": platform.processor() or None,
        "cpu_count": cpus, "load_avg_1m": load1, "load_avg_5m": load5, "low_power_mode": _low_power_mode(),
        "threads": {k: os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                               "VECLIB_MAXIMUM_THREADS") if k in os.environ},
        "scipy": _version("scipy"), "torch": _version("torch"), "onnxruntime": _version("onnxruntime"),
        "git_commit": _run(["git", "rev-parse", "--short", "HEAD"], cwd=repo) if repo else None,
        "git_dirty": bool(_run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo)) if repo else None,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    env["warnings"] = machine_warnings(env)
    return env


def machine_warnings(env: dict) -> list:
    out = []
    load, cpus = env.get("load_avg_1m"), env.get("cpu_count") or 1
    if load is not None and load > 0.5 * cpus:
        out.append(f"load average {load:.1f} on {cpus} CPUs: other processes are competing for the CPU, so absolute "
                   "times are inflated and noisy. Compare versions with `compare.py --ab`, which interleaves them.")
    if env.get("low_power_mode"):
        out.append("macOS Low Power Mode is on: the CPU is clocked down, absolute times are not representative.")
    return out


# --------------------------------------------------------------------------- #
# reports
# --------------------------------------------------------------------------- #
def better_direction(metric: str) -> int:
    """+1 if larger values of ``metric`` are better, -1 if smaller are, 0 if unknown."""
    if metric.endswith(HIGHER_IS_BETTER):
        return 1
    if metric.endswith(LOWER_IS_BETTER):
        return -1
    return 0


def fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if v != v:
            return "nan"
        a = abs(v)
        if a >= 1000:
            return f"{v:,.0f}"
        if a >= 100:
            return f"{v:.1f}"
        if a >= 1:
            return f"{v:.2f}"
        if a >= 0.01:
            return f"{v:.3f}"
        return f"{v:.2e}" if v else "0"
    return str(v)


def results_markdown(report: dict) -> str:
    env = report["env"]
    lines = [f"Environment: Python {env['python']}, NumPy {env['numpy']}"
             + (f" ({env['blas']})" if env.get("blas") else "")
             + f", {env['machine']}, {env['cpu_count']} CPUs"
             + (f", load {env['load_avg_1m']:.1f}" if env.get("load_avg_1m") is not None else "")
             + (", Low Power Mode" if env.get("low_power_mode") else "")
             + (f", commit {env['git_commit']}{' (dirty)' if env.get('git_dirty') else ''}"
                if env.get("git_commit") else ""), ""]
    for w in env.get("warnings", []):
        lines += [f"> **Warning:** {w}", ""]
    by_group: dict = {}
    for name, res in report["results"].items():
        by_group.setdefault(res.get("group", name.split("/")[0]), []).append((name, res))
    for group, rows in by_group.items():
        lines += [f"### {group}", "", "| Workload | Result | Spread | Notes |", "|---|---|---|---|"]
        for name, res in rows:
            if "error" in res:
                lines.append(f"| {name} | failed | | {res['error'][:120]} |")
                continue
            if "median_ms" in res:
                main = f"{fmt(res['median_ms'])} ms"
                if res.get("items_per_s"):
                    main += f" ({fmt(res['items_per_s'])} {res.get('item', 'items')}/s)"
                spread = f"±{100 * res['iqr_ms'] / (2 * res['median_ms']):.0f}%" if res["median_ms"] else ""
            else:
                main = ", ".join(f"{k}={fmt(v)}" for k, v in res.get("metrics", {}).items())
                spread = ""
            lines.append(f"| {name} | {main} | {spread} | {res.get('description', '')} |")
        lines.append("")
    return "\n".join(lines)


def dump_json(report: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=False, default=float)
        f.write("\n")
