"""Building from a checkout (tools/axyvora_build.py, pyproject.toml): a wheel holds exactly this source tree."""

import fnmatch
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _setuptools_version():
    try:
        from importlib.metadata import version

        return tuple(int(p) for p in version("setuptools").split(".")[:1])
    except Exception:  # not installed
        return (0,)


needs_setuptools = pytest.mark.skipif(_setuptools_version() < (77,), reason="builds need setuptools >= 77")


def _package_files(root):
    src = Path(root) / "src"
    return sorted(p.relative_to(src).as_posix() for p in (src / "axyvora").rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "my clöne of axyvora"
    root.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE", "NOTICE", "MANIFEST.in"):
        shutil.copy(ROOT / name, root)
    (root / "tools").mkdir()
    shutil.copy(ROOT / "tools" / "axyvora_build.py", root / "tools")
    shutil.copytree(ROOT / "src" / "axyvora", root / "src" / "axyvora", ignore=shutil.ignore_patterns("__pycache__"))
    return root


def _build_wheel(root, out):
    """What pip runs, with the installed setuptools (no isolated environment, so no network)."""
    code = ("import sys; out = sys.argv[1]; sys.path.insert(0, 'tools'); import axyvora_build as b; "
            "assert b.get_requires_for_build_wheel() == []; "
            "b.prepare_metadata_for_build_wheel(out + '/meta'); print(b.build_wheel(out))")
    (out / "meta").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(out)], cwd=root, env=env, capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert any((out / "meta").glob("*.dist-info/METADATA"))
    with zipfile.ZipFile(next(out.glob("*.whl"))) as zf:
        return sorted(n for n in zf.namelist() if ".dist-info/" not in n)


@needs_setuptools
def test_a_wheel_holds_the_checkout_and_nothing_an_earlier_build_left(checkout, tmp_path):
    for leftover in ("build/lib/axyvora/removed.py", "build/lib/axyvora/numeric/removed.pyx",
                     "src/axyvora/__pycache__/removed.cpython-39.pyc", "src/axyvora_ml.egg-info/SOURCES.txt"):
        (checkout / leftover).parent.mkdir(parents=True, exist_ok=True)
        (checkout / leftover).write_text("removed = True\n")
    before = sorted(p.relative_to(checkout).as_posix() for p in checkout.rglob("*"))
    assert _build_wheel(checkout, tmp_path / "one") == _package_files(checkout)
    # the build wrote nothing into the checkout, so the next one starts clean too
    assert sorted(p.relative_to(checkout).as_posix() for p in checkout.rglob("*")) == before

    (checkout / "src" / "axyvora" / "watermark.py").unlink()  # `git pull` of a version without this module
    files = _build_wheel(checkout, tmp_path / "two")
    assert files == _package_files(checkout) and "axyvora/watermark.py" not in files


@needs_setuptools
def test_a_wheel_builds_from_a_read_only_checkout(checkout, tmp_path):
    folders = [checkout] + [p for p in checkout.rglob("*") if p.is_dir()]
    for d in folders:
        d.chmod(0o555)
    try:
        assert _build_wheel(checkout, tmp_path / "out") == _package_files(checkout)
    finally:
        for d in folders:
            d.chmod(0o755)


def test_the_sdist_can_rebuild_itself():
    """pip builds a source archive with the backend inside it, which setuptools adds only if told to."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    backend = re.search(r'^build-backend = "(\w+)"', pyproject, flags=re.M).group(1)
    folder = re.search(r'^backend-path = \["(\w+)"\]', pyproject, flags=re.M).group(1)
    assert (ROOT / folder / f"{backend}.py").is_file()
    assert f"include {folder}/{backend}.py" in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert importlib.util.find_spec(backend) is None  # never importable from an installed axyvora


def test_uv_rebuilds_a_checkout_when_any_file_of_the_package_changes():
    """uv reuses its build of a checkout until one of these files changes: a kind of file missing here would
    leave `uvx --from .` and `uv tool install .` on the old version after an edit."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    keys = re.search(r"^cache-keys = \[.*?^\]", pyproject, flags=re.M | re.S).group(0)
    patterns = re.findall(r'file = "([^"]+)"', keys)
    assert "commit = true" in keys and "pyproject.toml" in patterns
    missed = [f for f in _package_files(ROOT) if not f.endswith("/py.typed")
              and not any(fnmatch.fnmatch(f"src/{f}", p.replace("**/", "")) for p in patterns)]
    assert missed == []


def test_the_dockerfile_copies_what_the_build_reads():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copied = " ".join(ln for ln in text.splitlines() if ln.startswith("COPY ") and "--from" not in ln).split()
    source = (ROOT / "tools" / "axyvora_build.py").read_text(encoding="utf-8")
    inputs = re.findall(r'"([^"]+)"', re.search(r"^INPUTS = \((.*?)\)", source, flags=re.M | re.S).group(1))
    assert set(inputs) | {"src", "tools/axyvora_build.py"} <= set(copied)
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert "build" in ignored and not {"src", "tools", "README.md"} & set(ignored)
