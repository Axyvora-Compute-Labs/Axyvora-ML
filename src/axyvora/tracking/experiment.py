"""File-based experiment tracking: runs with parameters, metrics, tags and artifacts.

Layout (plain files — easy to inspect, diff, sync and back up)::

    experiments/
      <experiment>/
        <run_id>/
          meta.json        name, status, start/end time, params, tags, environment
          metrics.jsonl    one line per logged value: {"key", "value", "step", "time"}
          histograms.jsonl one line per histogram: {"key", "step", "time", "edges", "counts"}
          artifacts/       files saved with log_artifact / log_model
          tensorboard/     optional TensorBoard event files (tensorboard=True)

Example::

    tracker = Tracker("experiments")
    with tracker.start_run("mnist", params={"lr": 1e-3}) as run:
        ax.Trainer(model, opt, callbacks=[TrackingCallback(run)]).fit(loader, epochs=5)
        run.log_model(model, x[:1])
    best = tracker.best_run("mnist", "val_accuracy", mode="max")
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import platform
import shutil
import subprocess
import threading
import time
import uuid
import warnings
from typing import Any, Iterator, Optional, Union

from ..train import Callback

__all__ = ["Run", "Tracker", "TrackingCallback", "TensorBoardCallback"]


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _git_commit(cwd: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _jsonable(v: Any) -> Any:
    try:
        json.dumps(v)
        return v
    except TypeError:
        if hasattr(v, "item") and getattr(v, "size", 2) == 1:
            return v.item()
        return str(v)


def _read_jsonl(path: str) -> list:
    """The records of a ``.jsonl`` file (none if there is no file).

    A run may be read while it logs, and a killed process leaves half a line at the end: a last line without its
    newline that does not parse is left out. Any other line that is not a JSON object is damage. It is skipped
    with a warning, so that one bad line does not take every run of the experiment with it.
    """
    if not os.path.exists(path):
        return []
    records, damaged = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                damaged += line.endswith("\n")
                continue
            if isinstance(rec, dict):
                records.append(rec)
            else:
                damaged += 1
    if damaged:
        warnings.warn(f"{path}: skipped {damaged} damaged line(s); the other records were read", stacklevel=3)
    return records


class Run:
    """One training run (create with :meth:`Tracker.start_run`)."""

    def __init__(self, path: str, meta: dict, tensorboard: bool = False) -> None:
        self.path, self.meta = path, meta
        self._lock = threading.Lock()
        self._metrics = open(os.path.join(path, "metrics.jsonl"), "a", encoding="utf-8")
        self._hist: Any = None
        self.writer = None
        if tensorboard:
            from .tensorboard import SummaryWriter

            self.writer = SummaryWriter(os.path.join(path, "tensorboard"))

    @property
    def run_id(self) -> str:
        return self.meta["run_id"]

    def _check_running(self) -> None:
        if self._metrics.closed:
            raise ValueError(f"run {self.run_id} has ended ({self.meta['status']}): start a new run to log more")

    def _save_meta(self) -> None:
        tmp = os.path.join(self.path, "meta.json.part")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=2)
        os.replace(tmp, os.path.join(self.path, "meta.json"))

    def log_params(self, params: dict) -> None:
        with self._lock:
            self.meta["params"].update({str(k): _jsonable(v) for k, v in params.items()})
            self._save_meta()
        if self.writer is not None:
            self.writer.add_hparams_text(self.meta["params"])

    def log_param(self, key: str, value: Any) -> None:
        self.log_params({key: value})

    def set_tags(self, **tags: Any) -> None:
        with self._lock:
            self.meta["tags"].update({k: str(v) for k, v in tags.items()})
            self._save_meta()

    def log_metric(self, key: str, value: Any, step: Optional[int] = None) -> None:
        value, step = float(value), _jsonable(step)
        with self._lock:
            self._check_running()
            self._metrics.write(json.dumps({"key": key, "value": value, "step": step, "time": time.time()}) + "\n")
            self._metrics.flush()
        if self.writer is not None:
            self.writer.add_scalar(key, value, step)

    def log_metrics(self, metrics: dict, step: Optional[int] = None) -> None:
        for k, v in metrics.items():
            self.log_metric(k, v, step)

    def log_histogram(self, key: str, values: Any, step: Optional[int] = None, bins: int = 30) -> None:
        """Record the distribution of ``values`` (weights, gradients, activations) at ``step``.

        Stored as bin edges and counts in ``histograms.jsonl`` (shown by ``axyvora dashboard``);
        non-finite values are dropped.
        """
        import numpy as np

        arr = np.asarray(values.numpy() if hasattr(values, "numpy") else values, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return
        lo, hi = float(arr.min()), float(arr.max())
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        counts, edges = np.histogram(arr, bins=int(bins), range=(lo, hi))
        rec = {"key": key, "step": _jsonable(step), "time": time.time(), "edges": [float(e) for e in edges],
               "counts": counts.tolist()}
        with self._lock:
            self._check_running()
            if self._hist is None:
                self._hist = open(os.path.join(self.path, "histograms.jsonl"), "a", encoding="utf-8")
            self._hist.write(json.dumps(rec) + "\n")
            self._hist.flush()
        if self.writer is not None:
            self.writer.add_histogram(key, arr, step)

    def log_artifact(self, source: Union[str, bytes], name: Optional[str] = None) -> str:
        """Copy a file (or write bytes) into the run's ``artifacts/``; returns the stored path."""
        art = os.path.join(self.path, "artifacts")
        os.makedirs(art, exist_ok=True)
        if isinstance(source, bytes):
            if not name:
                raise ValueError("name is required for byte artifacts")
            dest = os.path.join(art, os.path.basename(name))
            with open(dest, "wb") as f:
                f.write(source)
        else:
            dest = os.path.join(art, os.path.basename(name or source))
            shutil.copyfile(source, dest)
        return dest

    def log_model(self, model: Any, example_inputs: Any = None, name: str = "model.axm", **export_kw: Any) -> str:
        """Export ``model`` (Module/function with ``example_inputs``, or an ExportedProgram) as an artifact."""
        from ..deploy import ExportedProgram, export

        art = os.path.join(self.path, "artifacts")
        os.makedirs(art, exist_ok=True)
        dest = os.path.join(art, name)
        if isinstance(model, ExportedProgram):
            model.save(dest)
        else:
            if example_inputs is None:
                raise ValueError("example_inputs are required to export a model")
            export(model, example_inputs, dest, **export_kw)
        return dest

    def metric_history(self, key: Optional[str] = None) -> Union[dict, list]:
        return Tracker.read_metrics(self.path, key)

    def end(self, status: str = "FINISHED") -> None:
        with self._lock:
            if self.meta["status"] != "RUNNING":
                return
            self.meta.update({"status": status, "end_time": _now(), "duration_s": round(time.time()
                                                                                        - self.meta["_t0"], 3)})
            self._save_meta()
            self._metrics.close()
            if self._hist is not None:
                self._hist.close()
        if self.writer is not None:
            self.writer.close()

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type: Any, *exc: object) -> None:
        self.end("FAILED" if exc_type is not None else "FINISHED")

    def __repr__(self) -> str:
        return f"Run({self.meta['experiment']}/{self.run_id}, {self.meta['status']})"


class Tracker:
    """Create and query runs under ``root`` (see module docstring)."""

    def __init__(self, root: str = "experiments") -> None:
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def start_run(self, experiment: str = "default", name: Optional[str] = None, params: Optional[dict] = None,
                  tags: Optional[dict] = None, tensorboard: bool = False) -> Run:
        if not experiment or os.sep in experiment or "/" in experiment or experiment.startswith("."):
            raise ValueError(f"invalid experiment name {experiment!r}")
        run_id = _dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        path = os.path.join(self.root, experiment, run_id)
        os.makedirs(path)
        import numpy as np

        from .._version import __version__

        meta = {
            "run_id": run_id, "experiment": experiment, "name": name or run_id, "status": "RUNNING",
            "start_time": _now(), "end_time": None, "_t0": time.time(),
            "params": {str(k): _jsonable(v) for k, v in (params or {}).items()},
            "tags": {k: str(v) for k, v in (tags or {}).items()},
            "environment": {"axyvora": __version__, "numpy": np.__version__, "python": platform.python_version(),
                            "platform": platform.platform(), "git_commit": _git_commit(os.getcwd())},
        }
        run = Run(path, meta, tensorboard)
        run._save_meta()
        if run.writer is not None and meta["params"]:
            run.writer.add_hparams_text(meta["params"])
        return run

    def _run_dirs(self, experiment: Optional[str] = None) -> Iterator[str]:
        exps = [experiment] if experiment else sorted(os.listdir(self.root))
        for e in exps:
            edir = os.path.join(self.root, e)
            if not os.path.isdir(edir):
                continue
            for r in sorted(os.listdir(edir)):
                if os.path.isfile(os.path.join(edir, r, "meta.json")):
                    yield os.path.join(edir, r)

    @staticmethod
    def read_metrics(run_path: str, key: Optional[str] = None) -> Union[dict, list]:
        out: dict[str, list] = {}
        for rec in _read_jsonl(os.path.join(run_path, "metrics.jsonl")):
            out.setdefault(rec["key"], []).append((rec["step"], rec["value"]))
        return out.get(key, []) if key is not None else out

    @staticmethod
    def read_histograms(run_path: str, key: Optional[str] = None) -> Union[dict, list]:
        """``{key: [{"step", "edges", "counts"}, ...]}`` (or the list for one ``key``)."""
        out: dict[str, list] = {}
        for rec in _read_jsonl(os.path.join(run_path, "histograms.jsonl")):
            out.setdefault(rec.pop("key"), []).append(rec)
        return out.get(key, []) if key is not None else out

    def list_runs(self, experiment: Optional[str] = None) -> list[dict]:
        """Run metadata plus the last value of every metric (``metrics``).

        A run whose ``meta.json`` cannot be read (a full disk, a power cut) is left out with a warning.
        """
        runs = []
        for path in self._run_dirs(experiment):
            try:
                with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
                    meta = json.load(f)
            except ValueError as e:
                warnings.warn(f"run left out, its meta.json is damaged: {path} ({e})", stacklevel=2)
                continue
            meta.pop("_t0", None)
            meta["metrics"] = {k: v[-1][1] for k, v in self.read_metrics(path).items()}
            meta["path"] = path
            runs.append(meta)
        return runs

    def get_run(self, run_id: str) -> dict:
        for r in self.list_runs():
            if r["run_id"] == run_id:
                return r
        raise KeyError(f"run {run_id!r} not found")

    def best_run(self, experiment: str, metric: str, mode: str = "min") -> Optional[dict]:
        """The finished run with the lowest (``"min"``) or highest (``"max"``) last value of ``metric``.

        Runs where that value is NaN (training diverged) do not count; ``None`` if no run is left.
        """
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        runs = [r for r in self.list_runs(experiment)
                if r["status"] == "FINISHED" and not math.isnan(r["metrics"].get(metric, math.nan))]
        if not runs:
            return None
        return (min if mode == "min" else max)(runs, key=lambda r: r["metrics"][metric])

    def compare(self, experiment: str, metrics: list[str], params: Optional[list[str]] = None) -> str:
        """Markdown table of runs with chosen params and final metric values."""
        params = params or []
        rows = ["| run | status | " + " | ".join(params + metrics) + " |",
                "|---|---|" + "---|" * (len(params) + len(metrics))]
        for r in self.list_runs(experiment):
            cells = [str(r["params"].get(p, "")) for p in params]
            cells += [f"{r['metrics'][m]:.4g}" if m in r["metrics"] else "" for m in metrics]
            rows.append(f"| {r['name']} | {r['status']} | " + " | ".join(cells) + " |")
        return "\n".join(rows)


class TrackingCallback(Callback):
    """Log the Trainer's per-epoch metrics (and optionally per-batch loss) to a :class:`Run`.

    ``histograms=True`` also records every parameter's distribution (``weights/<name>``) and,
    when gradients are present, its gradient's (``grads/<name>``) at the end of each epoch.
    """

    def __init__(self, run: Run, log_batches_every: int = 0, histograms: bool = False) -> None:
        self.run, self.every = run, int(log_batches_every)
        self.histograms = bool(histograms)
        self._step = 0

    def on_batch_end(self, trainer: Any, step: int, logs: dict) -> None:
        self._step += 1
        if self.every and self._step % self.every == 0 and "loss" in logs:
            self.run.log_metric("batch_loss", logs["loss"], self._step)

    def on_epoch_end(self, trainer: Any, epoch: int, logs: dict) -> None:
        self.run.log_metrics({k: v for k, v in logs.items() if isinstance(v, (int, float))}, epoch)
        if self.histograms:
            for name, p in trainer.model.named_parameters():
                self.run.log_histogram(f"weights/{name}", p, epoch)
                if p.grad is not None:
                    self.run.log_histogram(f"grads/{name}", p.grad, epoch)


class TensorBoardCallback(Callback):
    """Write the Trainer's per-epoch metrics (and parameter histograms) to TensorBoard."""

    def __init__(self, log_dir: str = "runs", histograms: bool = False) -> None:
        from .tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir)
        self.histograms = histograms

    def on_epoch_end(self, trainer: Any, epoch: int, logs: dict) -> None:
        for k, v in logs.items():
            if isinstance(v, (int, float)):
                self.writer.add_scalar(k, v, epoch)
        if self.histograms:
            for name, p in trainer.model.named_parameters():
                self.writer.add_histogram(name, p.numpy(), epoch)
        self.writer.flush()

    def on_fit_end(self, trainer: Any) -> None:
        self.writer.flush()
