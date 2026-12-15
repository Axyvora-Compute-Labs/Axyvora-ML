"""The use cases (``axyvora.usecases``, and the ``usecases/`` scripts of a checkout) in their quick mode:
every quality gate must pass, and they run from a terminal, from Python and from a notebook."""

import importlib
import inspect
import os
import re
import subprocess
import sys
import types

import pytest

import axyvora as ax
from axyvora import usecases

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
USECASES = os.path.join(ROOT, "usecases")
NAMES = usecases.names()


def _checkout_module(name):
    """A ``usecases/<name>.py`` script of the checkout, imported as a module."""
    if USECASES not in sys.path:
        sys.path.insert(0, USECASES)
    return importlib.import_module(name)


def test_usecases_are_discovered():
    assert {"fraud_detection", "demand_forecasting", "predictive_maintenance", "benefits_triage",
            "network_intrusion", "federated_agencies"} <= set(NAMES)
    assert not any(n.startswith("_") for n in NAMES)
    assert ax.usecases is usecases and _checkout_module("run_all").discover() == NAMES
    with pytest.raises(ValueError, match="available"):
        usecases.run("no_such_use_case")


def test_checkout_scripts_run_the_package_code():
    common = _checkout_module("_common")
    assert common.Report is usecases.Report and common.main is usecases.main
    for name in NAMES:
        assert _checkout_module(name).run is importlib.import_module(f"axyvora.usecases.{name}").run


@pytest.mark.slow
@pytest.mark.parametrize("name", NAMES)
def test_usecase_quick_run_passes_its_gates(name, tmp_path):
    report = usecases.run(name, quick=True, workdir=str(tmp_path))
    failed = [f"{g['gate']}: {g['detail']}" for g in report.gates if not g["passed"]]
    assert report.gates and not failed, failed
    assert report.to_markdown().startswith(f"## {report.title}")
    assert repr(report) == f"Report({name!r}, quick run, {len(report.gates)} gates, all passed)"
    # governance: every shipped artifact hashed, the model audited, a model card with every gate
    assert report.artifacts and all(len(a["sha256"]) == 64 for a in report.artifacts)
    assert any(g["gate"].startswith("parameter audit") for g in report.gates)
    card = report.model_card()
    assert card.startswith(f"# Model card: {report.title}") and "## Intended use" in card and "## Out of scope" in card
    assert all(g["gate"] in card for g in report.gates) and all(a["sha256"] in card for a in report.artifacts)
    manifest = report.to_dict()["manifest"]
    assert manifest["seeds"] and manifest["axyvora"] == ax.__version__


def _fake_run(passed):
    def run(quick=False, workdir=None):
        rep = usecases.Report("fake", "Fake", quick)
        rep.metric("quick", quick)
        rep.gate("works", passed, "")
        return rep

    return run


def _rows(markdown, header):
    """The rows of the Markdown table that starts with ``header``, split on unescaped ``|``."""
    lines = markdown.splitlines()
    start = lines.index(header) + 2
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]])
    return rows


def test_report_tables_keep_a_pipe_in_its_cell(tmp_path, monkeypatch):
    """A gate detail such as ``max |exported - eager|`` must not split its Markdown table cell."""
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    rep = usecases.Report("fake", "Fake", True)
    rep.metric("a|b", 1.5)
    rep.gate("export parity", True, "max |exported - eager| = 0.00e+00")
    rep.describe(intended_use="tests", users="tests", out_of_scope="all else", data="none", limitations="none")
    (tmp_path / "m.axm").write_bytes(b"x")
    rep.artifact(str(tmp_path / "m.axm"), "model")
    gate = ["export parity", "pass", r"max \|exported - eager\| = 0.00e+00"]
    for text in (rep.to_markdown(), rep.model_card()):
        assert _rows(text, next(h for h in text.splitlines() if h.startswith("| Gate |"))) == [gate]
        assert _rows(text, "| Metric | Value |") == [[r"a\|b", "1.5"]]
    assert "set, a rerun" in rep.model_card()  # no SOURCE_DATE_EPOCH: the card says how to make files reproducible
    text = importlib.import_module("axyvora.usecases.__main__")._markdown(rep.to_dict())
    assert _rows(text, "| Gate | Result | Detail |") == [gate]
    assert _rows(text, "| Metric | Value |") == [[r"a\|b", "1.5"]]
    assert _rows(text, "| Artifact | SHA-256 |")[0][0] == "m.axm"


def test_main_in_a_terminal_exits_with_the_gates(capsys):
    with pytest.raises(SystemExit) as ok:
        usecases.main(_fake_run(True), ["--quick"])
    with pytest.raises(SystemExit) as bad:
        usecases.main(_fake_run(False), [])
    assert ok.value.code == 0 and bad.value.code == 1
    with pytest.raises(SystemExit) as typo:  # in a terminal, an unknown option is an error
        usecases.main(_fake_run(True), ["--quik"])
    assert typo.value.code == 2
    assert "[PASS] works" in capsys.readouterr().out


def test_main_in_a_notebook_returns_the_report(monkeypatch, tmp_path):
    """A Jupyter kernel runs with its own arguments; ``%run script.py --quick`` sets ``sys.argv`` for one run."""
    monkeypatch.setitem(sys.modules, "ipykernel", types.ModuleType("ipykernel"))
    monkeypatch.setattr(sys, "argv", ["ipykernel_launcher.py", "-f", str(tmp_path / "kernel-1.json")])
    report = usecases.main(_fake_run(False))  # a failing gate is reported, not raised as SystemExit
    assert report.metrics["quick"] is False and not report.passed
    monkeypatch.setattr(sys, "argv", ["demand_forecasting.py", "--quick"])
    assert usecases.main(_fake_run(True)).metrics["quick"] is True


@pytest.mark.slow
def test_usecase_source_pasted_into_a_notebook_cell(monkeypatch, tmp_path):
    """What a user does with a use case in Jupyter: paste the module's source into a cell and run it."""
    monkeypatch.setitem(sys.modules, "ipykernel", types.ModuleType("ipykernel"))
    monkeypatch.setattr(sys, "argv", ["ipykernel_launcher.py", "-f", str(tmp_path / "k.json"), "--quick",
                                      "--workdir", str(tmp_path / "work")])
    module = importlib.import_module("axyvora.usecases.demand_forecasting")
    cell = {"__name__": "__main__"}  # a notebook cell runs as __main__, with no __file__
    exec(compile(inspect.getsource(module), "<cell>", "exec"), cell)
    assert "run" in cell and os.path.isfile(tmp_path / "work" / "demand.axm")


def test_python_m_usecases_runner(tmp_path):
    env = {**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")}
    listed = subprocess.run([sys.executable, "-m", "axyvora.usecases", "--list"], capture_output=True, text=True,
                            timeout=120, env=env)
    assert listed.returncode == 0 and listed.stdout.split() == NAMES, listed.stderr
    unknown = subprocess.run([sys.executable, "-m", "axyvora.usecases", "--only", "nope"], capture_output=True,
                             text=True, timeout=120, env=env)
    assert unknown.returncode == 2 and "available" in unknown.stderr


@pytest.mark.slow
def test_python_m_usecases_runs_one_in_its_own_process(tmp_path):
    """The runner starts each use case with ``python -m axyvora.usecases.<name>``, importing this axyvora."""
    out = tmp_path / "out"
    proc = subprocess.run([sys.executable, "-m", "axyvora.usecases", "--quick", "--only", "demand_forecasting",
                           "--out", str(out)], capture_output=True, text=True, timeout=1200, cwd=str(tmp_path),
                          env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "1 passed, 0 failed" in proc.stdout and (out / "demand_forecasting.json").is_file()
    assert (out / "REPORT.md").read_text(encoding="utf-8").startswith("# Use-case reports (quick runs)")
    written = sorted(p.name for p in out.iterdir() if p.is_file())
    assert written == ["REPORT.md", "demand_forecasting.card.md", "demand_forecasting.json"]
    assert all(b"\r\n" not in (out / name).read_bytes() for name in written)  # the same bytes on every platform


def test_manifest_and_card_record_source_date_epoch(tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1765843200")
    rep = usecases.Report("fake", "Fake", True)
    (tmp_path / "m.axm").write_bytes(b"x")
    rep.artifact(str(tmp_path / "m.axm"), "model")
    assert rep.manifest()["source_date_epoch"] == 1765843200
    card = rep.model_card()
    assert "`SOURCE_DATE_EPOCH=1765843200`" in card and "| source_date_epoch | 1765843200 |" in card
    monkeypatch.delenv("SOURCE_DATE_EPOCH")
    assert "source_date_epoch" not in rep.manifest()


def test_audit_gate_names_each_shipped_model(tmp_path):
    """A use case shipping two models gets one audit gate and one parameter count per model."""
    import axyvora.nn as nn

    rep = usecases.Report("fake", "Fake", True)
    rep.audit(nn.Linear(3, 2))
    rep.audit(nn.Linear(4, 4), "classifier")
    rep.audit(nn.Linear(2, 1), "anomaly detector")
    assert [g["gate"] for g in rep.gates] == ["parameter audit: no critical findings",
                                              "parameter audit of the classifier: no critical findings",
                                              "parameter audit of the anomaly detector: no critical findings"]
    assert (rep.metrics["model_parameters"], rep.metrics["classifier_parameters"],
            rep.metrics["anomaly_detector_parameters"]) == (8, 20, 3)
