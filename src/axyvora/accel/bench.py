"""Benchmark harness: models x backends x modes x precisions x batch sizes.

For every combination the harness records:

* ``compile_s`` - time to build (trace, optimise, export, create sessions; for ``torch-compile``
  this includes Inductor's code generation on the build example);
* ``first_call_ms`` - the first call at that batch size (warm-up cost; includes re-tracing or
  recompiling when the backend specialises on shapes);
* ``p50/p95/p99_ms``, ``mean_ms ± std_ms`` per call, and ``round_mean_ms ± round_std_ms`` over the
  timing rounds (see :mod:`axyvora.accel.stats`), ``throughput`` (samples/s ± std);
* ``peak_mb`` - extra memory allocated by one call (activations, temporaries, outputs), measured
  with ``tracemalloc`` for NumPy-backed backends and ``torch.cuda.max_memory_allocated`` on CUDA;
  ``weights_mb`` - parameters and buffers;
* ``max_abs_err`` / ``max_rel_err`` against eager float32 of the same framework (``max_rel`` is
  ``max|out - ref| / max|ref|``) and ``accuracy_ok`` (within :data:`~axyvora.accel.base.TOLERANCES`);
* ``graph_breaks`` and ``graphs`` (graphs compiled so far: recompilations + 1);
* ``speedup`` - eager p50 / this p50 for the same model, framework, precision and batch
  (``torch-*`` backends are compared with ``torch-eager``), and ``speedup_vs_axyvora_eager``.

The summary gives geometric-mean speedups per backend/mode/precision. Results go to
``results.json`` (environment, configuration, rows, summary), ``results.csv`` and ``summary.md``,
plus ``latency_<model>.png`` plots when matplotlib is installed and ``plot=True``.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .. import _onnxruntime
from .base import (
    TOLERANCES,
    BackendUnavailable,
    compare_outputs,
    framework_of,
    get_backend,
    optimize,
    reference_outputs,
)
from .memory import measure_peak, model_bytes, parse_bytes
from .models import get_model
from .stats import geomean, time_calls

logger = logging.getLogger("axyvora.accel")

__all__ = ["BenchConfig", "BenchReport", "run_benchmark", "environment", "BACKEND_ALIASES"]

BACKEND_ALIASES = {"inductor": "torch-compile", "torch.compile": "torch-compile", "onnxrt": "onnxruntime",
                   "ort": "onnxruntime", "trt": "tensorrt", "xla": "tf-xla", "ts": "torchscript",
                   "torch": "torch-eager"}

ROW_FIELDS = ["model", "framework", "backend", "mode", "precision", "batch", "status", "reason", "compile_s",
              "first_call_ms", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "round_mean_ms", "round_std_ms",
              "iters", "throughput", "throughput_std", "peak_mb", "weights_mb", "max_abs_err", "max_rel_err",
              "accuracy_ok", "graph_breaks", "graphs", "micro_batch", "speedup", "speedup_vs_fp32",
              "speedup_vs_axyvora_eager"]


@dataclass
class BenchConfig:
    """What to benchmark and how (every field has a command-line flag; see ``python -m axyvora.accel bench -h``)."""

    models: Sequence[str] = ("mlp",)
    backends: Sequence[str] = ("eager", "compile")
    #: modes per backend, e.g. ``{"compile": ["default", "reduce-overhead"]}`` (default: the backend's first mode)
    modes: dict = field(default_factory=dict)
    batch_sizes: Sequence[int] = (1, 8, 32, 128)
    precisions: Sequence[str] = ("fp32",)
    rounds: int = 5
    #: seconds of timed calls per measurement, split across the rounds
    min_time: float = 0.5
    warmup: int = 3
    max_iters: int = 10_000
    seed: int = 0
    device: str = "cpu"
    dynamic: bool = True
    memory: bool = True
    memory_limit: Optional[str] = None
    explain: bool = True
    out_dir: Optional[str] = None
    plot: bool = False
    #: BLAS / torch / ONNX Runtime threads (``None``: leave the libraries' defaults)
    threads: Optional[int] = None

    @classmethod
    def from_dict(cls, d: dict) -> "BenchConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown benchmark settings {sorted(unknown)}; known: {sorted(known)}")
        return cls(**d)


def _git_commit() -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True,
                             timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                               capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def environment(config: Optional[BenchConfig] = None) -> dict:
    """Machine, library versions, load and settings, so a result can be reproduced and judged."""
    import importlib.util

    from .. import __version__

    env: dict = {"axyvora": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
                 "machine": platform.machine(), "processor": platform.processor() or None,
                 "cpu_count": os.cpu_count(), "numpy": np.__version__, "git_commit": _git_commit(),
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        from ..hardware import inventory

        inv = inventory()
        env["blas"] = inv.get("blas")
        env["cpu"] = inv.get("cpu") or inv.get("cpu_brand")
    except Exception:  # noqa: BLE001 - informational
        pass
    for mod in ("torch", "onnxruntime", "tensorflow", "torch_tensorrt", "scipy"):
        if importlib.util.find_spec(mod) is not None:
            try:
                env[mod] = (_onnxruntime.load() if mod == "onnxruntime" else __import__(mod)).__version__
            except Exception:  # noqa: BLE001
                env[mod] = "installed"
    if hasattr(os, "getloadavg"):
        env["load_avg_1m"] = round(os.getloadavg()[0], 2)
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=5).stdout
            env["low_power_mode"] = any(line.split()[:1] == ["lowpowermode"] and line.split()[-1] == "1"
                                        for line in out.splitlines())
        except (OSError, subprocess.SubprocessError):
            pass
    warnings = []
    if env.get("load_avg_1m") and env["load_avg_1m"] > 0.5 * (os.cpu_count() or 1):
        warnings.append(f"load average {env['load_avg_1m']} on {os.cpu_count()} CPUs: other processes compete for "
                        "the CPU, so times are inflated and noisy")
    if env.get("low_power_mode"):
        warnings.append("macOS Low Power Mode is on: the CPU is clocked down")
    env["warnings"] = warnings
    if config is not None:
        env["seed"] = config.seed
        env["threads"] = config.threads
    return env


def _set_threads(n: Optional[int]) -> None:
    if not n:
        return
    try:
        from ..hardware import set_num_threads

        set_num_threads(n)
    except Exception as e:  # noqa: BLE001
        logger.warning("could not set BLAS threads: %s", e)
    try:
        import torch

        torch.set_num_threads(n)
    except ImportError:
        pass


def _seed_everything(seed: int) -> None:
    from ..random import manual_seed

    manual_seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


class BenchReport:
    """Rows of measurements with the environment, configuration and summary."""

    def __init__(self, env: dict, config: BenchConfig, rows: list, summary: dict) -> None:
        self.env, self.config, self.rows, self.summary = env, config, rows, summary

    def ok_rows(self) -> list:
        return [r for r in self.rows if r["status"] == "ok"]

    def to_dict(self) -> dict:
        return {"schema": 1, "env": self.env, "config": asdict(self.config), "rows": self.rows, "summary": self.summary}

    def to_json(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=_json_default)
        return path

    def to_csv(self, path: str) -> str:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ROW_FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in self.rows:
                w.writerow({k: _csv_value(r.get(k)) for k in ROW_FIELDS})
        return path

    def to_markdown(self) -> str:
        return _markdown(self)

    def save(self, out_dir: str, plot: bool = False) -> dict:
        os.makedirs(out_dir, exist_ok=True)
        paths = {"json": self.to_json(os.path.join(out_dir, "results.json")),
                 "csv": self.to_csv(os.path.join(out_dir, "results.csv"))}
        with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
            f.write(self.to_markdown())
        paths["markdown"] = os.path.join(out_dir, "summary.md")
        if plot:
            paths["plots"] = plot_latency(self, out_dir)
        return paths


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _csv_value(v: Any) -> Any:
    if isinstance(v, float):
        return f"{v:.6g}"
    return "" if v is None else v


def _resolve_backend(name: str) -> str:
    return BACKEND_ALIASES.get(name, name)


def _base_row(model: str, fw: str, backend: str, mode: str, precision: str, batch: int) -> dict:
    row = dict.fromkeys(ROW_FIELDS)
    row.update(model=model, framework=fw, backend=backend, mode=mode, precision=precision, batch=batch)
    return row


def _cell_peak(runner: Any, native: tuple, backend: Any, device: str) -> Optional[float]:
    if backend.memory_visible:
        _, peak, _ = measure_peak(runner, *native)
        return peak / 2 ** 20
    if backend.framework == "torch" and device == "cuda":
        import torch

        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        runner(*native)
        torch.cuda.synchronize()
        return (torch.cuda.max_memory_allocated() - base) / 2 ** 20
    return None


def _measure(om: Any, backend: Any, inputs: tuple, ref: list, config: BenchConfig, row: dict) -> None:
    runner = om.runner
    if om.micro_batch is not None:
        from .memory import run_micro_batched

        arrays = list(inputs)

        def call() -> Any:
            return run_micro_batched(runner, arrays, om.micro_batch)

        t0 = time.perf_counter()
        got = call()
        row["first_call_ms"] = 1e3 * (time.perf_counter() - t0)
        timer = None
        native: tuple = ()
    else:
        native = runner.prepare(inputs)

        def call() -> Any:
            return runner(*native)

        t0 = time.perf_counter()
        out = call()
        runner.sync()
        row["first_call_ms"] = 1e3 * (time.perf_counter() - t0)
        got = runner.to_numpy(out)
        timer = runner.timer(native) if hasattr(runner, "timer") else None
    acc = compare_outputs(got, ref)
    row["max_abs_err"], row["max_rel_err"] = acc["max_abs"], acc["max_rel"]
    row["accuracy_ok"] = bool(acc["max_rel"] <= TOLERANCES[row["precision"]])
    st = time_calls(call, runner.sync, min_time=config.min_time, rounds=config.rounds, warmup=config.warmup,
                    max_iters=config.max_iters, timer=timer)
    for k in ("p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "round_mean_ms", "round_std_ms", "iters"):
        row[k] = st[k]
    b = row["batch"]
    row["throughput"] = b / (st["round_mean_ms"] * 1e-3) if st["round_mean_ms"] > 0 else None
    if row["throughput"]:
        row["throughput_std"] = row["throughput"] * st["round_std_ms"] / st["round_mean_ms"]
    if config.memory:
        if om.micro_batch is not None:
            _, peak, _ = measure_peak(call)
            row["peak_mb"] = peak / 2 ** 20
        else:
            row["peak_mb"] = _cell_peak(runner, native, backend, config.device)
    stats = om.stats()
    row["graphs"] = stats.get("graphs")
    row["micro_batch"] = om.micro_batch
    row["status"] = "ok"


def run_benchmark(config: BenchConfig, progress: Optional[Callable[[str], None]] = None) -> BenchReport:
    """Run the sweep described by ``config``; never raises for a failing or unavailable backend (see rows)."""
    say = progress or logger.info
    _set_threads(config.threads)
    _seed_everything(config.seed)
    env = environment(config)
    for w in env["warnings"]:
        say(f"note: {w}")
    rows: list = []
    backends = [_resolve_backend(b) for b in config.backends]
    for model_name in config.models:
        spec = get_model(model_name)
        base_model = spec.build()
        models = {framework_of(base_model): base_model}
        wants_torch = any(get_backend(b).framework == "torch" for b in backends)
        if wants_torch and spec.torch_twin is not None and "torch" not in models:
            try:
                models["torch"] = spec.torch_twin(base_model)
            except ImportError:
                pass
        refs: dict = {}

        def reference(fw: str, batch: int, _models: dict = models, _refs: dict = refs, _spec: Any = spec) -> list:
            if (fw, batch) not in _refs:
                _refs[(fw, batch)] = reference_outputs(_models[fw], _spec.make_inputs(batch, config.seed + batch))
            return _refs[(fw, batch)]

        build_batch = next((b for b in sorted(config.batch_sizes) if b >= 2), sorted(config.batch_sizes)[0])
        for precision in config.precisions:
            for bname in backends:
                be = get_backend(bname)
                for mode in config.modes.get(bname) or config.modes.get(be.name) or [be.modes[0]]:
                    template = [_base_row(spec.name, be.framework, be.name, mode, precision, b)
                                for b in config.batch_sizes]
                    model = models.get(be.framework)
                    # a missing package or device first: without torch there is no torch twin either,
                    # and "needs torch" is the reason worth reporting
                    reason = be.availability(config.device)
                    if reason is None and model is None:
                        reason = f"no {be.framework} version of model {spec.name!r}"
                    if reason is None and mode not in be.modes:
                        reason = f"mode {mode!r} not in {list(be.modes)}"
                    if reason is None and precision not in be.precisions:
                        reason = f"{be.name} supports {list(be.precisions)}" + \
                            (" (NumPy has no bfloat16 arithmetic)" if precision == "bf16" and
                             be.framework == "axyvora" else "")
                    if reason:
                        say(f"skip {spec.name} {be.name}/{mode} {precision}: {reason}")
                        rows += [dict(r, status="skipped", reason=reason) for r in template]
                        continue
                    limit = config.memory_limit if (config.memory_limit and be.memory_visible) else None
                    say(f"build {spec.name} {be.name}/{mode} {precision} (example batch {build_batch})")
                    try:
                        om = optimize(model, be.name, mode, limit,
                                      example_inputs=spec.make_inputs(build_batch, config.seed),
                                      dynamic=config.dynamic, precision=precision, device=config.device,
                                      check=False, explain=config.explain and be.captures_graph)
                    except BackendUnavailable as e:
                        rows += [dict(r, status="skipped", reason=str(e)) for r in template]
                        continue
                    except Exception as e:  # noqa: BLE001 - recorded, the sweep goes on
                        logger.debug("build failed", exc_info=True)
                        say(f"  error: {type(e).__name__}: {e}")
                        rows += [dict(r, status="error", reason=f"build: {type(e).__name__}: {e}") for r in template]
                        continue
                    breaks = om.graph_breaks.num_breaks if om.graph_breaks is not None else None
                    for row in template:
                        row.update(compile_s=om.compile_seconds, graph_breaks=breaks,
                                   weights_mb=model_bytes(model) / 2 ** 20 if be.framework == "axyvora" else None)
                        try:
                            _measure(om, be, spec.make_inputs(row["batch"], config.seed + row["batch"]),
                                     reference(be.framework, row["batch"]), config, row)
                            say(f"  batch {row['batch']:>4}: p50 {row['p50_ms']:.3f} ms, "
                                f"max_rel_err {row['max_rel_err']:.1e}")
                        except Exception as e:  # noqa: BLE001
                            logger.debug("measurement failed", exc_info=True)
                            row.update(status="error", reason=f"{type(e).__name__}: {e}")
                            say(f"  batch {row['batch']}: error {type(e).__name__}: {e}")
                        rows.append(row)
                    del om
    _speedups(rows)
    report = BenchReport(env, config, rows, _summary(rows))
    if config.out_dir:
        report.save(config.out_dir, plot=config.plot)
    return report


def _speedups(rows: list) -> None:
    """``speedup``: eager of the same framework and precision / this p50; ``speedup_vs_fp32``: the same
    against fp32 eager (what a lower precision buys over the default); ``speedup_vs_axyvora_eager``."""
    eager = {(r["model"], r["framework"], r["precision"], r["batch"]): r for r in rows
             if r["status"] == "ok" and r["backend"] in ("eager", "torch-eager", "tf-eager")}
    ax_eager = {(r["model"], r["precision"], r["batch"]): r for r in rows
                if r["status"] == "ok" and r["backend"] == "eager"}
    for r in rows:
        if r["status"] != "ok":
            continue
        base = eager.get((r["model"], r["framework"], r["precision"], r["batch"]))
        if base and r["p50_ms"]:
            r["speedup"] = base["p50_ms"] / r["p50_ms"]
        base32 = eager.get((r["model"], r["framework"], "fp32", r["batch"]))
        if base32 and r["p50_ms"]:
            r["speedup_vs_fp32"] = base32["p50_ms"] / r["p50_ms"]
        axb = ax_eager.get((r["model"], r["precision"], r["batch"]))
        if axb and r["p50_ms"]:
            r["speedup_vs_axyvora_eager"] = axb["p50_ms"] / r["p50_ms"]


def _summary(rows: list) -> dict:
    groups: dict = {}
    for r in rows:
        if r["status"] == "ok" and r.get("speedup"):
            key = f"{r['backend']}/{r['mode']}/{r['precision']}"
            g = groups.setdefault(key, {"speedups": [], "vs_fp32": [], "vs_ax": [], "acc": True, "cells": 0})
            g["speedups"].append(r["speedup"])
            if r.get("speedup_vs_fp32"):
                g["vs_fp32"].append(r["speedup_vs_fp32"])
            if r.get("speedup_vs_axyvora_eager"):
                g["vs_ax"].append(r["speedup_vs_axyvora_eager"])
            g["acc"] = g["acc"] and bool(r["accuracy_ok"])
            g["cells"] += 1
    return {
        "geomean_speedup": {k: geomean(v["speedups"]) for k, v in groups.items()},
        "geomean_speedup_vs_fp32": {k: geomean(v["vs_fp32"]) for k, v in groups.items() if v["vs_fp32"]},
        "geomean_speedup_vs_axyvora_eager": {k: geomean(v["vs_ax"]) for k, v in groups.items() if v["vs_ax"]},
        "all_accurate": {k: v["acc"] for k, v in groups.items()},
        "cells": {k: v["cells"] for k, v in groups.items()},
        "skipped": sorted({f"{r['backend']}/{r['mode']}/{r['precision']}: {r['reason']}" for r in rows
                           if r["status"] == "skipped"}),
        "errors": sorted({f"{r['model']} {r['backend']}/{r['mode']}/{r['precision']} batch {r['batch']}: "
                          f"{r['reason']}" for r in rows if r["status"] == "error"}),
    }


def _fmt(v: Any, spec: str = ".3g") -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return format(v, spec)
    return str(v)


def _markdown(rep: BenchReport) -> str:
    env, cfg = rep.env, rep.config
    lines = ["# Axyvora accel benchmark", "",
             f"axyvora {env.get('axyvora')} · Python {env.get('python')} · NumPy {env.get('numpy')}"
             + "".join(f" · {k} {env[k]}" for k in ("torch", "onnxruntime", "tensorflow") if env.get(k))
             + f" · {env.get('machine')} ({env.get('cpu_count')} CPUs) · commit {env.get('git_commit')}",
             f"seed {cfg.seed} · {cfg.rounds} rounds · {cfg.min_time}s timed per cell · warm-up {cfg.warmup} · "
             f"dynamic={cfg.dynamic} · device {cfg.device}", ""]
    lines += [f"> **Note:** {w}" for w in env.get("warnings", [])]
    if env.get("warnings"):
        lines.append("")
    batches = list(cfg.batch_sizes)
    for model in dict.fromkeys(r["model"] for r in rep.rows):
        lines += [f"## {model}", "", "p50 latency in ms per call (speed-up vs eager of the same framework); "
                  "accuracy = max relative error vs eager fp32.", "",
                  "| backend | mode | precision | compile s | " + " | ".join(f"batch {b}" for b in batches)
                  + " | max rel err | peak MB (largest batch) | graph breaks |",
                  "|---|---|---|---:|" + "---:|" * len(batches) + "---:|---:|---:|"]
        groups: dict = {}
        for r in rep.rows:
            if r["model"] == model:
                groups.setdefault((r["backend"], r["mode"], r["precision"]), {})[r["batch"]] = r
        for (be, mode, prec), cells in groups.items():
            first = next(iter(cells.values()))
            if all(c["status"] != "ok" for c in cells.values()):
                lines.append(f"| {be} | {mode} | {prec} | – | " + " | ".join("–" for _ in batches)
                             + f" | {first['status']}: {str(first['reason'])[:80]} | | |")
                continue
            vals = []
            for b in batches:
                c = cells.get(b)
                if c is None or c["status"] != "ok":
                    vals.append(c["status"] if c else "–")
                else:
                    vals.append(f"{c['p50_ms']:.3g}" + (f" ({c['speedup']:.2f}×)" if c.get("speedup") else ""))
            ok = [c for c in cells.values() if c["status"] == "ok"]
            err = max((c["max_rel_err"] for c in ok if c["max_rel_err"] is not None), default=None)
            flag = "" if all(c["accuracy_ok"] for c in ok) else " ⚠"
            largest = max(ok, key=lambda c: c["batch"])
            lines.append(f"| {be} | {mode} | {prec} | {_fmt(first['compile_s'], '.2f')} | " + " | ".join(vals)
                         + f" | {_fmt(err, '.1e')}{flag} | {_fmt(largest['peak_mb'], '.1f')} | "
                         f"{_fmt(first['graph_breaks'])} |")
        lines.append("")
    lines += ["## Geometric-mean speed-up", "", "Against eager of the same framework at the same precision, "
              "against fp32 eager of the same framework, and against Axyvora eager at the same precision.", "",
              "| backend/mode/precision | vs eager (same framework) | vs eager fp32 | vs Axyvora eager | cells | "
              "all within tolerance |", "|---|---:|---:|---:|---:|---|"]
    s = rep.summary
    vs32 = s.get("geomean_speedup_vs_fp32", {})
    for k, v in sorted(s["geomean_speedup"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v:.2f}× | {_fmt(vs32.get(k), '.2f')} | "
                     f"{_fmt(s['geomean_speedup_vs_axyvora_eager'].get(k), '.2f')} | "
                     f"{s['cells'][k]} | {'yes' if s['all_accurate'][k] else 'no'} |")
    if s["skipped"]:
        lines += ["", "**Skipped:**", ""] + [f"* {x}" for x in s["skipped"]]
    if s["errors"]:
        lines += ["", "**Errors:**", ""] + [f"* {x}" for x in s["errors"]]
    return "\n".join(lines) + "\n"


def plot_latency(rep: BenchReport, out_dir: str) -> list:
    """``latency_<model>.png``: p50 latency vs batch size per backend (needs matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib is not installed: skipping plots (pip install matplotlib)")
        return []
    paths = []
    for model in dict.fromkeys(r["model"] for r in rep.rows):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        series: dict = {}
        for r in rep.rows:
            if r["model"] == model and r["status"] == "ok":
                series.setdefault(f"{r['backend']}/{r['mode']}/{r['precision']}", []).append((r["batch"], r["p50_ms"]))
        for label, pts in series.items():
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=label)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("batch size")
        ax.set_ylabel("p50 latency (ms)")
        ax.set_title(f"{model}: latency per call")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        path = os.path.join(out_dir, f"latency_{model}.png")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def config_from_file(path: str) -> dict:
    """Settings from a JSON file (keys are :class:`BenchConfig` fields)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "memory_limit" in data and data["memory_limit"] is not None:
        parse_bytes(data["memory_limit"])  # validate early
    return data
