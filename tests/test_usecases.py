"""The production use cases (``usecases/``) in their quick mode: every quality gate must pass."""

import importlib
import os
import sys

import pytest

import axyvora as ax  # noqa: F401  (the use cases import it too; this keeps the facet tests honest)

HERE = os.path.dirname(os.path.abspath(__file__))
USECASES = os.path.join(os.path.dirname(HERE), "usecases")
sys.path.insert(0, USECASES)
run_all = importlib.import_module("run_all")


def test_usecases_are_discovered():
    names = run_all.discover()
    assert {"fraud_detection", "demand_forecasting", "predictive_maintenance"} <= set(names)
    assert "run_all" not in names and not any(n.startswith("_") for n in names)


@pytest.mark.slow
@pytest.mark.parametrize("name", run_all.discover())
def test_usecase_quick_run_passes_its_gates(name, tmp_path):
    report = importlib.import_module(name).run(quick=True, workdir=str(tmp_path))
    failed = [f"{g['gate']}: {g['detail']}" for g in report.gates if not g["passed"]]
    assert report.gates and not failed, failed
    assert report.to_markdown().startswith(f"## {report.title}")
