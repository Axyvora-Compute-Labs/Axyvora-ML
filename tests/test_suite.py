"""Tests for ``axyvora.suite``: every suite points at real facets, templates, extras and guides."""

import os
import re

import pytest

from axyvora import _facets, cli, scaffold, suite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _extras():
    with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as f:
        text = f.read()
    block = text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
    return set(re.findall(r"^(\w+) *=", block, flags=re.M))


@pytest.mark.parametrize("s", suite.suites(), ids=lambda s: s.name)
def test_suite_references_exist(s):
    for f in s.facets:
        _facets.get(f)  # raises KeyError for an unknown facet
    assert len(set(s.facets)) == len(s.facets)
    assert set(s.templates) <= set(scaffold.TEMPLATES)
    assert set(s.extras) <= _extras()
    assert set(s.extras) <= set(suite._EXTRAS)
    assert os.path.exists(os.path.join(ROOT, "docs", s.guide.split("#")[0]))


def test_every_template_belongs_to_a_suite():
    used = {t for s in suite.suites() for t in s.templates}
    assert used == set(scaffold.TEMPLATES)


def test_get_and_unknown():
    assert suite.get("hft").title == "High-frequency trading"
    with pytest.raises(KeyError, match="no suite"):
        suite.get("nope")


def test_doctor_in_this_environment_has_no_errors():
    rows = suite.doctor()
    assert rows and not [r for r in rows if r.status == "error"]
    names = [(r.kind, r.name) for r in rows]
    assert len(names) == len(set(names))  # each check once, even when suites share facets


def test_doctor_reports_missing_packages_and_tools():
    rows = suite.doctor("production", find_module=lambda m: None)
    missing = {r.name for r in rows if r.status == "missing"}
    assert {"grpc", "onnx", "onnxruntime"} <= missing
    assert all("pip install" in r.detail for r in rows if r.status == "missing")
    rows = suite.doctor("edge", which=lambda t: None)
    assert [r for r in rows if r.kind == "tool"][0].status == "missing"
    text = suite.report("edge", rows)
    assert "[--] tool" in text and text.isascii()


def test_environment_files():
    conda = suite.environment("research")
    assert "name: axyvora-research" in conda and "axyvora-ml[fast]>=" in conda and "conda-forge" in conda
    assert suite.environment("edge", "requirements").strip().splitlines()[-1].startswith("axyvora-ml>=")
    assert suite.environment("production", "pip", package=".") == "python -m pip install '.[grpc,onnx]'\n"
    with pytest.raises(ValueError):
        suite.environment("research", "poetry")


def test_cli(tmp_path, capsys):
    assert cli.main(["suite"]) == 0
    listing = capsys.readouterr().out
    assert all(name in listing for name in suite.SUITES)
    assert cli.main(["suite", "show", "edge"]) == 0
    out = capsys.readouterr().out
    assert "ax.firmware" in out and "--template edge" in out
    assert cli.main(["suite", "doctor", "genai"]) == 0
    assert "checks:" in capsys.readouterr().out
    target = tmp_path / "environment.yml"
    assert cli.main(["suite", "env", "hft", "-o", str(target)]) == 0
    assert "axyvora-hft" in target.read_text()
    assert cli.main(["suite", "show"]) == 2
    assert cli.main(["suite", "show", "nope"]) == 2
