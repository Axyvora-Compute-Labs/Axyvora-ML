"""Tests for ``axyvora.suite``: every suite points at real facets, templates, extras and guides."""

import os
import re
import sys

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
    # where every package has a release (the others are covered by the tests below)
    monkeypatch.setattr(suite, "_python", lambda: (3, 13))
    monkeypatch.setattr(suite, "_machine", lambda: ("linux", "x86_64"))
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
    cases = [((3, 15), ("linux", "x86_64"), True), ((3, 14), ("darwin", "x86_64"), True),
             ((3, 14), ("darwin", "arm64"), False), ((3, 13), ("darwin", "x86_64"), False),
             ((3, 14), ("win32", "AMD64"), False)]
    for py, machine, left_out in cases:
        monkeypatch.setattr(suite, "_python", lambda py=py: py)
        monkeypatch.setattr(suite, "_machine", lambda machine=machine: machine)
        rows = {r.name: r for r in suite.doctor("production", find_module=absent)}
        if left_out:
            assert "no onnxruntime release for this Python and platform" in rows["onnxruntime"].detail, (py, machine)
        else:
            assert rows["onnxruntime"].detail == 'pip install "axyvora-ml[onnx]"', (py, machine)
        assert rows["onnx"].detail == 'pip install "axyvora-ml[onnx]"'  # onnx itself installs everywhere


def test_doctor_notes_match_the_markers_in_pyproject():
    """For each package the doctor checks, its extra's environment markers in pyproject.toml include it
    exactly where the doctor's rule does not say it is left out (Pythons 3.9 to 3.16, six platforms)."""
    tomllib = pytest.importorskip("tomllib") if sys.version_info >= (3, 11) else pytest.importorskip("tomli")
    pytest.importorskip("packaging")
    from packaging.requirements import Requirement

    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        extras = tomllib.load(f)["project"]["optional-dependencies"]
    dist = {"grpc": "grpcio", "cupy": "cupy-cuda12x"}  # import name -> distribution name
    machines = [("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "x86_64"), ("darwin", "arm64"),
                ("win32", "AMD64"), ("win32", "ARM64")]
    for extra, modules in suite._EXTRAS.items():
        for mod in modules:
            lines = [Requirement(r) for r in extras[extra] if Requirement(r).name == dist.get(mod, mod)]
            assert lines, (extra, mod)
            for minor in range(9, 17):
                for plat, mach in machines:
                    env = {"python_version": f"3.{minor}", "python_full_version": f"3.{minor}.0", "sys_platform": plat,
                           "platform_machine": mach, "os_name": "nt" if plat == "win32" else "posix", "extra": extra}
                    included = any(r.marker is None or r.marker.evaluate(env) for r in lines)
                    rule = suite._LEFT_OUT.get(mod)
                    left_out = bool(rule and rule[0]((3, minor), plat, mach))
                    assert included != left_out, (extra, mod, f"3.{minor}", plat, mach)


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
