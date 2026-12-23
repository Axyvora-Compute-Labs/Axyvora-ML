"""Check built distributions before they are uploaded to PyPI.

    python -m build && python tools/build_runtime.py --sdist
    python tools/check_dist.py dist/

For ``axyvora-ml`` (wheel and sdist) and, when present, ``axyvora-runtime``: the version matches
``src/axyvora/_version.py`` (or ``--version``); the main wheel ships every project template, the
type marker, the viewer page and the license files; the runtime wheel leaves out exactly the
training facets of the manifest; the sdists contain what is needed to rebuild. ``twine check``
validates the metadata rendering separately. Standard library only; exits 1 on any problem.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import re
import sys
import tarfile
import zipfile
from typing import Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src", "axyvora")


def _version() -> str:
    text = open(os.path.join(SRC, "_version.py"), encoding="utf-8").read()
    return re.search(r'__version__ = "([^"]+)"', text).group(1)


def _runtime_excludes() -> list:
    spec = importlib.util.spec_from_file_location("build_runtime", os.path.join(ROOT, "tools", "build_runtime.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EXCLUDE + mod.EXCLUDE_DATA


def _metadata(names: list, read) -> str:
    meta = next((n for n in names if n.endswith(".dist-info/METADATA")), None)
    return read(meta).decode("utf-8") if meta else ""


def check(dist: str, version: Optional[str] = None) -> tuple:
    """``(problems, summary lines)`` for the distributions in ``dist``."""
    version = version or _version()
    problems, summary = [], []
    templates = sorted(d for d in os.listdir(os.path.join(SRC, "_templates"))
                       if os.path.isdir(os.path.join(SRC, "_templates", d)))
    files = {os.path.basename(p): p for p in glob.glob(os.path.join(dist, "*"))}

    def expect(pattern: str, required: bool = True) -> Optional[str]:
        hits = [p for n, p in files.items() if re.fullmatch(pattern, n)]
        if len(hits) > 1:
            problems.append(f"several files match {pattern}: {sorted(map(os.path.basename, hits))}")
        if not hits:
            if required:
                problems.append(f"missing: {pattern} (version {version})")
            return None
        return hits[0]

    v = re.escape(version)
    main_whl = expect(rf"axyvora_ml-{v}-py3-none-any\.whl")
    main_sdist = expect(rf"axyvora_ml-{v}\.tar\.gz")
    rt_whl = expect(rf"axyvora_runtime-{v}-py3-none-any\.whl", required=False)
    rt_sdist = expect(rf"axyvora_runtime-{v}\.tar\.gz", required=False)
    stray = [n for n in files if not any(n == os.path.basename(p or "") for p in (main_whl, main_sdist, rt_whl,
                                                                                   rt_sdist))]
    if stray:
        problems.append(f"unexpected files in {dist} (stale builds?): {sorted(stray)}")

    if main_whl:
        z = zipfile.ZipFile(main_whl)
        names = z.namelist()
        for t in templates:
            if not any(n.startswith(f"axyvora/_templates/{t}/") and n.endswith(".tmpl") for n in names):
                problems.append(f"{os.path.basename(main_whl)}: project template {t!r} is missing")
        for need in ("axyvora/py.typed", "axyvora/__main__.py", "axyvora/_facets.py", "axyvora/viewer/_template.py"):
            if need not in names:
                problems.append(f"{os.path.basename(main_whl)}: {need} is missing")
        for need in _data_files():  # setuptools ships only the data files pyproject.toml lists
            if need not in names:
                problems.append(f"{os.path.basename(main_whl)}: data file {need} is missing "
                                "(add it to [tool.setuptools.package-data])")
        if any(n.startswith("tests/") or "/tests/test_" in n and "_templates" not in n for n in names):
            problems.append(f"{os.path.basename(main_whl)}: test files leaked into the wheel")
        meta = _metadata(names, z.read)
        for field in ("Name: axyvora-ml", f"Version: {version}", "License-File: LICENSE", "License-File: NOTICE",
                      "Requires-Python:", "Description-Content-Type: text/markdown"):
            if field not in meta:
                problems.append(f"{os.path.basename(main_whl)}: METADATA lacks {field!r}")
        summary.append(f"{os.path.basename(main_whl)}: {len(names)} files, {len(templates)} templates, "
                       f"{os.path.getsize(main_whl) / 1e3:.0f} kB")

    if rt_whl:
        z = zipfile.ZipFile(rt_whl)
        names = z.namelist()
        for rel in _runtime_excludes():
            path = f"axyvora/{rel}"
            if any(n == path or n.startswith(path + "/") for n in names):
                problems.append(f"{os.path.basename(rt_whl)}: training-only {rel} must not be shipped")
        if "axyvora/_flavor.py" not in names:
            problems.append(f"{os.path.basename(rt_whl)}: axyvora/_flavor.py is missing")
        excluded = [f"axyvora/{rel}" for rel in _runtime_excludes()]
        for need in _data_files():
            if not any(need == x or need.startswith(x + "/") for x in excluded) and need not in names:
                problems.append(f"{os.path.basename(rt_whl)}: data file {need} is missing "
                                "(add it to package-data in tools/build_runtime.py)")
        meta = _metadata(names, z.read)
        if f"Version: {version}" not in meta or "Name: axyvora-runtime" not in meta:
            problems.append(f"{os.path.basename(rt_whl)}: METADATA name/version mismatch")
        summary.append(f"{os.path.basename(rt_whl)}: {len(names)} files, {os.path.getsize(rt_whl) / 1e3:.0f} kB")

    for sdist in (main_sdist, rt_sdist):
        if not sdist:
            continue
        with tarfile.open(sdist) as tar:
            names = tar.getnames()
        top = os.path.basename(sdist)[: -len(".tar.gz")]
        for need in ("pyproject.toml", "README.md", "LICENSE", "NOTICE", "src/axyvora/__init__.py",
                     "src/axyvora/_version.py") + (("tools/axyvora_build.py",) if sdist == main_sdist else ()):
            if f"{top}/{need}" not in names:
                problems.append(f"{os.path.basename(sdist)}: {need} is missing")
        summary.append(f"{os.path.basename(sdist)}: {len(names)} entries, {os.path.getsize(sdist) / 1e3:.0f} kB")
    return problems, summary


def _data_files() -> list:
    """Every file of the package that is not Python source (templates, py.typed, ...), as wheel paths."""
    found = []
    for dirpath, dirnames, files in os.walk(SRC):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for f in files:
            if not f.endswith((".py", ".pyc")):
                rel = os.path.relpath(os.path.join(dirpath, f), os.path.dirname(SRC)).replace(os.sep, "/")
                found.append(rel)
    return sorted(found)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Check built distributions before uploading them.")
    parser.add_argument("dist", nargs="?", default=os.path.join(ROOT, "dist"))
    parser.add_argument("--version", help="expected version (default: src/axyvora/_version.py)")
    args = parser.parse_args(argv)
    problems, summary = check(args.dist, args.version)
    for line in summary:
        print(f"ok  {line}")
    for p in problems:
        print(f"ERROR  {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
