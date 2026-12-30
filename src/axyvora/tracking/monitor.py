"""Live inference monitoring: input/output drift against a reference sample.

An :class:`InferenceMonitor` turns every request into per-feature values —
tabular inputs ``(n, d)`` give one feature per column, higher-rank inputs
(images, sequences) give their per-sample mean and standard deviation, and
model outputs give the predicted class and its confidence (2-D outputs) or the
value itself (1-D) — keeps the last ``window`` rows, and compares them with the
same features of the reference data using :class:`~axyvora.tracking.drift.DriftDetector`.

Attach monitors to a server — ``ModelServer(..., monitors={"digits": monitor})`` —
to expose drift as Prometheus gauges on ``/metrics`` and as a JSON report on
``GET /v1/models/<name>/monitoring``.
"""

from __future__ import annotations

import collections
import threading
import time
import warnings
from typing import Any, Optional

import numpy as np

from .drift import DriftDetector, DriftReport

__all__ = ["InferenceMonitor", "features_of"]


def features_of(arrays: dict[str, Any], kind: str = "input") -> dict[str, np.ndarray]:
    """Per-row monitoring features of a ``{name: array}`` batch (see module docstring)."""
    out: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        a = np.asarray(value)
        if a.ndim == 0:
            a = a.reshape(1)
        if kind == "output" and a.ndim == 2 and a.shape[1] > 1:
            out[f"{name}.class"] = a.argmax(axis=1)
            probs = a - a.max(axis=1, keepdims=True)
            probs = np.exp(probs) / np.exp(probs).sum(axis=1, keepdims=True) if (a.min() < 0 or a.max() > 1) else a
            out[f"{name}.confidence"] = probs.max(axis=1).astype(np.float64)
        elif a.ndim == 1:
            out[name] = a
        elif a.ndim == 2:
            for j in range(a.shape[1]):
                out[f"{name}[{j}]"] = a[:, j]
        else:
            flat = a.reshape(a.shape[0], -1).astype(np.float64)
            out[f"{name}.mean"] = flat.mean(axis=1)
            out[f"{name}.std"] = flat.std(axis=1)
    return out


def _some(names: Any, limit: int = 5) -> str:
    names = list(names)
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


class InferenceMonitor:
    """Track live inputs/outputs of a model and report drift (see module docstring).

    Args:
        reference_inputs: ``{input name: array}`` (or one array for single-input models).
        reference_outputs: model outputs on the reference inputs (optional, enables output drift).
        window: number of recent rows kept for comparison.
        min_samples: rows needed before a report is produced.
        report_interval: seconds a computed report is cached (reports run on ``/metrics`` scrapes).
        detector_kw: forwarded to :class:`DriftDetector` (thresholds, ``categorical``...).
    """

    def __init__(self, reference_inputs: Any, reference_outputs: Optional[dict] = None, window: int = 1000,
                 min_samples: int = 100, report_interval: float = 10.0, input_name: str = "input",
                 **detector_kw: Any) -> None:
        if not isinstance(reference_inputs, dict):
            reference_inputs = {input_name: reference_inputs}
        self.input_name = input_name
        ref = features_of(reference_inputs, "input")
        self._input_features = set(ref)
        if reference_outputs is not None:
            ref.update(features_of(reference_outputs, "output"))
        self.monitor_outputs = reference_outputs is not None
        self.detector = DriftDetector(ref, **detector_kw)
        self.window, self.min_samples, self.report_interval = int(window), int(min_samples), report_interval
        if self.min_samples > self.window:
            raise ValueError(f"min_samples ({self.min_samples}) is larger than window ({self.window}): "
                             "there would never be a report")
        self._warned = False
        self._buffers = {k: collections.deque(maxlen=self.window) for k in ref}
        self._lock = threading.Lock()
        self.total = 0
        self._cached: Optional[DriftReport] = None
        self._cached_at = 0.0

    def observe(self, inputs: dict, outputs: Optional[dict] = None) -> None:
        """Record one request (``{name: array}`` inputs and outputs)."""
        feats = features_of(inputs, "input")
        if self.monitor_outputs and outputs is not None:
            feats.update(features_of(outputs, "output"))
        unseen = [k for k in self._buffers if k not in feats and (outputs is not None or k in self._input_features)]
        if unseen and not self._warned:
            self._warned = True
            warnings.warn(f"no drift report is possible: requests have the features {_some(feats)}, but the reference "
                          f"has {_some(unseen)}. Name the reference data like the model's inputs and outputs "
                          "({name: array}, or input_name= for one array).", stacklevel=2)
        with self._lock:
            n = 0
            for k, buf in self._buffers.items():
                if k in feats:
                    buf.extend(np.asarray(feats[k]).tolist())
                    n = len(feats[k])
            self.total += n

    @property
    def samples(self) -> int:
        with self._lock:
            return min(len(b) for b in self._buffers.values())

    def report(self, force: bool = False) -> Optional[DriftReport]:
        """Drift report of the current window (``None`` until ``min_samples`` rows were seen)."""
        now = time.monotonic()
        if not force and self._cached is not None and now - self._cached_at < self.report_interval:
            return self._cached
        with self._lock:
            n = min(len(b) for b in self._buffers.values())
            if n < self.min_samples:
                return None
            current = {k: np.asarray(list(b)[-n:]) for k, b in self._buffers.items()}
        rep = self.detector.detect(current)
        self._cached, self._cached_at = rep, now
        return rep

    def prometheus(self, model: str) -> list[str]:
        """Prometheus exposition lines for this model's drift gauges."""
        from ..serving.server import _label

        model = _label(model)
        lines = [f'axyvora_monitor_samples_total{{model="{model}"}} {self.total}']
        rep = self.report()
        if rep is None:
            return lines
        lines.append(f'axyvora_drift_detected{{model="{model}"}} {int(rep.dataset_drift)}')
        lines.append(f'axyvora_drift_share{{model="{model}"}} {rep.share:.4f}')
        for feat, r in rep.features.items():
            lab = f'model="{model}",feature="{_label(feat)}"'
            lines.append(f"axyvora_drift_psi{{{lab}}} {r['psi']:.6f}")
            lines.append(f"axyvora_drift_p_value{{{lab}}} {r['p_value']:.6g}")
        return lines
