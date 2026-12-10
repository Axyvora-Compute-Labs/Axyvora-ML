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


def test_doctor_reports_missing_packages_and_tools(monkeypatch):
    # on a Python every package has a release for (3.15 is covered by the test below)
    monkeypatch.setattr(suite, "_python", lambda: (3, 14))
    rows = suite.doctor("production", find_module=lambda m: None)
    missing = {r.name for r in rows if r.status == "missing"}
    assert {"grpc", "onnx", "onnxruntime"} <= missing
    assert all("pip install" in r.detail for r in rows if r.status == "missing")
    rows = suite.doctor("edge", which=lambda t: None)
    assert [r for r in rows if r.kind == "tool"][0].status == "missing"
    text = suite.report("edge", rows)
    assert "[--] tool" in text and text.isascii()


def test_doctor_explains_packages_an_extra_leaves_out(monkeypatch):
    absent = lambda m: None  # noqa: E731
    monkeypatch.setattr(suite, "_python", lambda: (3, 15))
    rows = {r.name: r for r in suite.doctor("production", find_module=absent)}
    assert "no onnxruntime release for this Python" in rows["onnxruntime"].detail
    assert rows["onnx"].detail == 'pip install "axyvora-ml[onnx]"'  # onnx itself installs on 3.15
    monkeypatch.setattr(suite, "_python", lambda: (3, 14))
    rows = {r.name: r for r in suite.doctor("production", find_module=absent)}
    assert rows["onnxruntime"].detail == 'pip install "axyvora-ml[onnx]"'


def test_doctor_notes_match_the_markers_in_pyproject():
    """Every ``python_version <`` marker on an extra's package has a matching doctor note, and back."""
    with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as f:
        block = f.read().split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
    marked = {name: tuple(int(p) for p in version.split("."))
              for name, version in re.findall(r'"([A-Za-z0-9_.-]+)[^";]*; *python_version *< *\'([0-9.]+)\'"', block)}
    modules = {m for mods in suite._EXTRAS.values() for m in mods}
    assert {n: v for n, v in marked.items() if n in modules} == \
        {n: floor for n, (floor, _) in suite._NOT_FROM_PYTHON.items()}


def test_environment_files(monkeypatch):
    import axyvora as ax

    monkeypatch.setattr(ax, "_releases_url", lambda: "https://github.com/owner/repo/releases")
    # by default from this version's GitHub release (a wheel, or the repository for a .dev version): not PyPI
    research, production = scaffold._install_requirement(extras=("fast",)), \
        scaffold._install_requirement(extras=("grpc", "onnx"))
    assert research.startswith("axyvora-ml[fast] @ ") and "github.com/owner/repo" in research
    conda = suite.environment("research")
    assert "name: axyvora-research" in conda and "conda-forge" in conda and f'      - "{research}"' in conda
    assert suite.environment("edge", "requirements").strip().splitlines()[-1] == scaffold._install_requirement()
    assert suite.environment("production", "requirements").endswith(f"\n{production}\n")
    assert suite.environment("production", "pip") == f'python -m pip install "{production}"\n'
    # other sources, as given (double quotes: the command also works in cmd.exe)
    assert suite.environment("production", "pip", package=".") == 'python -m pip install ".[grpc,onnx]"\n'
    mirror = "https://example.org/axyvora_ml-1.0.0-py3-none-any.whl"
    assert suite.environment("production", "pip", package=mirror) == \
        f'python -m pip install "axyvora-ml[grpc,onnx] @ {mirror}"\n'
    assert suite.environment("edge", "requirements", package=mirror).endswith(f"\naxyvora-ml @ {mirror}\n")
    plain = suite.environment("research", "requirements", package="axyvora-ml").strip().splitlines()[-1]
    assert plain == f"axyvora-ml[fast]>={ax.__version__.split('.dev')[0]}"
    with pytest.raises(ValueError):
        suite.environment("research", "poetry")


def test_suite_requirements_are_valid_for_pip(monkeypatch):
    """Each line ``axyvora suite env NAME --format requirements`` writes is a requirement pip accepts."""
    import axyvora as ax

    pytest.importorskip("packaging")
    from packaging.requirements import Requirement

    monkeypatch.setattr(ax, "_releases_url", lambda: "https://github.com/owner/repo/releases")
    for s in suite.suites():
        line = suite.environment(s.name, "requirements").strip().splitlines()[-1]
        req = Requirement(line)
        assert req.name == "axyvora-ml" and set(req.extras) == set(s.extras), line
        assert req.url is not None and "github.com/owner/repo" in req.url, line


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
