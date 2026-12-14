"""Use cases: end-to-end pipelines that solve a realistic problem and check their own results.

Each use case generates data with the structure of the real problem, trains, compares against the
baselines a practitioner would use, makes a business decision with the model, ships it (export,
serving or firmware), and ends with quality gates: named pass/fail checks. Each run also records
the SHA-256 of every file it ships, audits the shipped model's parameters and writes a model card.

* ``fraud_detection``: card-transaction fraud with cost-sensitive alerts, served over HTTP with a
  registry entry and a drift monitor
* ``demand_forecasting``: 14-day forecasts for 40 SKUs that drive replenishment orders
* ``predictive_maintenance``: vibration diagnosis as int8 C firmware for a microcontroller
* ``benefits_triage``: routing public-benefit claims to review, fairly across groups, with reasons
* ``network_intrusion``: known attacks and an attack family never seen in training, at a
  false-alarm budget
* ``federated_agencies``: one model across agencies that keep their records, with secure aggregation

They are installed with the package, so they run anywhere it is installed::

    python -m axyvora.usecases --quick                  # all of them on small data, about 30 s
    python -m axyvora.usecases.demand_forecasting       # one of them, full size

and from Python or a notebook::

    from axyvora import usecases

    report = usecases.run("demand_forecasting", quick=True)
    report.passed, report.metrics["model_mase"]

``docs/usecases.md`` describes each one and the results of the full runs.
"""

from __future__ import annotations

import importlib
import os
import pkgutil
from typing import Optional

from axyvora.usecases._common import (
    Report,
    batch_latency,
    expected_calibration_error,
    fit_temperature,
    load_test,
    main,
    parity,
    workdir_for,
)

__all__ = ["Report", "batch_latency", "expected_calibration_error", "fit_temperature", "load_test", "main",
           "names", "parity", "run", "workdir_for"]


def names() -> list:
    """The use cases in this package: module names, sorted."""
    return sorted(m.name for m in pkgutil.iter_modules([os.path.dirname(__file__)]) if not m.name.startswith("_"))


def run(name: str, quick: bool = False, workdir: Optional[str] = None) -> Report:
    """Run the use case ``name`` in this process and return its :class:`Report`.

    ``quick`` uses smaller data and fewer training steps; ``workdir`` is where models and files go
    (default: a new temporary directory). ``report.print()`` shows it, ``report.passed`` says whether
    every gate passed.
    """
    available = names()
    if name not in available:
        raise ValueError(f"unknown use case {name!r}; available: {available}")
    return importlib.import_module(f"{__name__}.{name}").run(quick=quick, workdir=workdir)
