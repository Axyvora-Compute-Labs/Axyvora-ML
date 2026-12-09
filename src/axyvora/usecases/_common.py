"""Shared pieces of the use cases: reports with quality gates, and the deployment checks every use
case runs (export, parity of the exported artifact, serving under concurrent load).

A use case is a module with ``run(quick=False, workdir=None) -> Report``. A :class:`Report` holds
metrics, timings and *gates*: named pass/fail checks (accuracy against a baseline, latency against
a budget, parity of the exported file, ...). ``python -m axyvora.usecases`` and the tests fail when a
gate fails.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Optional

import numpy as np

import axyvora as ax


class Report:
    """Metrics, timings and pass/fail gates of one use-case run."""

    def __init__(self, name: str, title: str, quick: bool) -> None:
        self.name, self.title, self.quick = name, title, quick
        self.metrics: dict[str, Any] = {}
        self.timings: dict[str, float] = {}
        self.gates: list[dict] = []
        self.notes: list[str] = []

    def metric(self, key: str, value: Any) -> Any:
        self.metrics[key] = float(value) if isinstance(value, (np.floating, np.integer)) else value
        return value

    def gate(self, name: str, passed: bool, detail: str) -> bool:
        self.gates.append({"gate": name, "passed": bool(passed), "detail": detail})
        return bool(passed)

    def note(self, text: str) -> None:
        self.notes.append(text)

    @contextlib.contextmanager
    def timed(self, key: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.timings[key] = time.perf_counter() - t0

    def __repr__(self) -> str:
        failed = sum(not g["passed"] for g in self.gates)
        return (f"Report({self.name!r}, {'quick' if self.quick else 'full'} run, {len(self.gates)} gates, "
                f"{'all passed' if self.passed else f'{failed} failed'})")

    @property
    def passed(self) -> bool:
        return all(g["passed"] for g in self.gates)

    def to_dict(self) -> dict:
        return {"name": self.name, "title": self.title, "quick": self.quick, "passed": self.passed,
                "metrics": self.metrics, "timings_s": {k: round(v, 4) for k, v in self.timings.items()},
                "gates": self.gates, "notes": self.notes}

    def to_markdown(self) -> str:
        lines = [f"## {self.title}", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {_fmt(v)} |" for k, v in self.metrics.items()]
        lines += ["", "| Stage | Seconds |", "|---|---|"]
        lines += [f"| {k} | {v:.2f} |" for k, v in self.timings.items()]
        lines += ["", "| Gate | Result | Detail |", "|---|---|---|"]
        lines += [f"| {g['gate']} | {'pass' if g['passed'] else '**FAIL**'} | {g['detail']} |" for g in self.gates]
        if self.notes:
            lines += [""] + [f"* {n}" for n in self.notes]
        return "\n".join(lines)

    def print(self) -> None:
        print(f"\n== {self.title} ({'quick' if self.quick else 'full'} run)")
        width = max([len(k) for k in self.metrics] + [10])
        for k, v in self.metrics.items():
            print(f"  {k:<{width}}  {_fmt(v)}")
        print("  timings: " + ", ".join(f"{k} {v:.2f}s" for k, v in self.timings.items()))
        for g in self.gates:
            print(f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['gate']}: {g['detail']}")
        for n in self.notes:
            print(f"  note: {n}")


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def workdir_for(name: str, workdir: Optional[str]) -> str:
    path = workdir or tempfile.mkdtemp(prefix=f"axyvora-{name}-")
    os.makedirs(path, exist_ok=True)
    return path


def _in_notebook() -> bool:
    """Inside a Jupyter kernel (Jupyter, JupyterLab, VS Code, Colab), whose command line is not ours."""
    return "ipykernel" in sys.modules


def main(run: Callable[..., Report], argv: Optional[list] = None) -> Optional[Report]:
    """Command-line entry point shared by the use cases.

    In a terminal it reads ``argv`` (default: the command line) and exits with status 1 when a gate
    fails. In a notebook (a use case pasted into a cell, or ``%run`` with options) it ignores the
    kernel's own arguments, does not exit, and returns the :class:`Report`.
    """
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="smaller data, fewer epochs (CI smoke run)")
    parser.add_argument("--workdir", help="where to write models and reports (default: a temporary directory)")
    parser.add_argument("--json", help="write the report as JSON")
    notebook = _in_notebook()
    if notebook and argv is None:
        args = parser.parse_known_args()[0]  # the kernel runs with `-f kernel.json`; `%run x.py --quick` works
    else:
        args = parser.parse_args(argv)
    report = run(quick=args.quick, workdir=args.workdir)
    report.print()
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)
    if notebook:
        return report
    sys.exit(0 if report.passed else 1)


# --------------------------------------------------------------------------- #
# metrics not in ax.metrics
# --------------------------------------------------------------------------- #
def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Mean |observed rate - predicted probability| over equal-mass probability bins, weighted by size."""
    order = np.argsort(p)
    err = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            err += len(chunk) * abs(float(y[chunk].mean()) - float(p[chunk].mean()))
    return err / len(p)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling for a binary logit: the T minimising the validation log-loss (grid + refine)."""
    def nll(t: float) -> float:
        z = logits / t
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 41))
    best = min(grid, key=nll)
    fine = best * np.exp(np.linspace(-0.1, 0.1, 21))
    return float(min(fine, key=nll))


# --------------------------------------------------------------------------- #
# deployment checks
# --------------------------------------------------------------------------- #
def parity(session: Any, model: Any, inputs: tuple) -> float:
    """Max |exported - eager| over the outputs for the given inputs."""
    with ax.no_grad():
        ref = model(*[ax.tensor(a) for a in inputs])
    got = session.run(*inputs)
    ref_leaves = [t.numpy() for t in ax.tree.tree_leaves(ref)]
    got_leaves = ax.tree.tree_leaves(got)
    return float(max(np.max(np.abs(np.asarray(g, dtype=np.float64) - r)) for g, r in zip(got_leaves, ref_leaves)))


def load_test(call: Callable[[int], Any], clients: int = 8, per_client: int = 50) -> dict:
    """Run ``call(i)`` from ``clients`` threads; returns throughput, latency percentiles and errors."""
    lat: list = []
    errors: list = []
    lock = threading.Lock()

    def worker(w: int) -> None:
        for i in range(per_client):
            t0 = time.perf_counter()
            try:
                call(w * per_client + i)
            except Exception as e:  # noqa: BLE001 - counted and reported
                with lock:
                    errors.append(repr(e))
                continue
            with lock:
                lat.append(time.perf_counter() - t0)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(clients)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    ms = np.array(lat) * 1e3
    return {"requests": len(lat), "errors": len(errors), "first_error": errors[0] if errors else None,
            "req_per_s": len(lat) / wall if wall > 0 else 0.0,
            "p50_ms": float(np.percentile(ms, 50)) if len(ms) else float("nan"),
            "p99_ms": float(np.percentile(ms, 99)) if len(ms) else float("nan")}


def batch_latency(session: Any, inputs: tuple, repeats: int = 200) -> dict:
    """In-process latency of an InferenceSession: median and p99 per call."""
    for _ in range(5):
        session.run(*inputs)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        session.run(*inputs)
        times.append(time.perf_counter() - t0)
    ms = np.array(times) * 1e3
    return {"p50_ms": float(np.percentile(ms, 50)), "p99_ms": float(np.percentile(ms, 99))}
