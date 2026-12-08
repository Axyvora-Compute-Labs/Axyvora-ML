"""Experiment tracking and MLOps (``axyvora.tracking``).

* :class:`SummaryWriter` — TensorBoard event files without TensorFlow;
* :class:`Tracker` / :class:`Run` — file-based experiment tracking (params, metrics, artifacts),
  with :class:`TrackingCallback` / :class:`TensorBoardCallback` for the ``Trainer``;
* :func:`serve_dashboard` / ``axyvora dashboard`` — a live page of metric charts, weight and
  gradient histograms, machine load and a run table for the runs a ``Tracker`` writes;
* :class:`ModelRegistry` — versioned models with stages and history (servable with
  ``axyvora serve --repository``);
* :class:`DriftDetector` / :class:`InferenceMonitor` — data drift (KS, PSI, chi-square,
  Jensen–Shannon) offline and on a live server;
* :func:`evaluate_classification` / :func:`evaluate_regression` — evaluation reports
  (Markdown / HTML / JSON).
"""

from .dashboard import DashboardServer, serve_dashboard, system_snapshot
from .drift import DriftDetector, DriftReport, chi2_test, js_distance, ks_2samp, psi
from .experiment import Run, TensorBoardCallback, Tracker, TrackingCallback
from .monitor import InferenceMonitor
from .registry import STAGES, ModelRegistry
from .report import EvaluationReport, evaluate_classification, evaluate_regression, expected_calibration_error
from .tensorboard import SummaryWriter

__all__ = ["SummaryWriter", "Tracker", "Run", "TrackingCallback", "TensorBoardCallback", "ModelRegistry", "STAGES",
           "DriftDetector", "DriftReport", "InferenceMonitor", "ks_2samp", "psi", "chi2_test", "js_distance",
           "EvaluationReport", "evaluate_classification", "evaluate_regression", "expected_calibration_error",
           "DashboardServer", "serve_dashboard", "system_snapshot"]
