"""Does ``pip install axyvora-ml`` need a compiler anywhere NumPy alone does not?

For every supported CPython (the ``Programming Language :: Python :: 3.X`` classifiers) and every major
platform, this resolves ``pyproject.toml``'s dependencies the way pip would on that machine, with wheels
only and every transitive dependency included (``uv pip compile --only-binary :all:`` for that target).
A combination fails when some package has no wheel there: ``pip install`` would then compile it from
source, which fails without a compiler, or stop when the package has no source archive either.
Combinations where NumPy itself has no wheel are skipped: they need a compiler with or without Axyvora's
other dependencies. Environment markers in ``pyproject.toml`` leave a package out where it has no wheel.

::

    python tools/check_wheels.py                    # every Python and platform; exit 1 on a gap
    python tools/check_wheels.py --python 3.15      # one Python version
    python tools/check_wheels.py --extra cpu        # the default install plus an extra

Needs uv (``pip install uv``) and network access to pypi.org; sends nothing but package names.
macOS is checked from macOS 14 (``MACOS_MIN``). Alpine and other musl Linux are not covered: environment
markers cannot tell musl from glibc, and jaxlib and onnxruntime publish no musl wheels, so there
``pip install --no-deps`` plus NumPy is the documented way.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The oldest macOS the default install covers. macOS 13 no longer gets security updates, and ONNX Runtime
#: publishes Apple-silicon wheels for macOS 14 and newer only (none for Python 3.14 on macOS 13).
MACOS_MIN = "14.0"

#: platform name -> uv's --python-platform target
PLATFORMS = {
    "linux-x86_64": "x86_64-unknown-linux-gnu",
    "linux-aarch64": "aarch64-unknown-linux-gnu",
    "macos-arm64": "aarch64-apple-darwin",
    "macos-x86_64": "x86_64-apple-darwin",
    "windows-amd64": "x86_64-pc-windows-msvc",
    "windows-arm64": "aarch64-pc-windows-msvc",
}


def supported_pythons(pyproject: str) -> list:
    """The ``3.X`` versions named in the trove classifiers, oldest first."""
    with open(pyproject, encoding="utf-8") as f:
        found = set(re.findall(r'"Programming Language :: Python :: (3\.\d+)"', f.read()))
    return sorted(found, key=lambda v: tuple(int(p) for p in v.split(".")))


def numpy_requirement(pyproject: str) -> str:
    with open(pyproject, encoding="utf-8") as f:
        match = re.search(r'"(numpy[^";]*)"', f.read().split("dependencies = [", 1)[1])
    return match.group(1) if match else "numpy"


def resolve(uv: str, source: str, python: str, target: str, extras: tuple = ()) -> tuple:
    """``(ok, message)``: whether ``source`` resolves for ``python`` on ``target`` with wheels only."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [uv, "pip", "compile", source, "--python-version", python, "--python-platform", target,
               "--only-binary", ":all:", "--no-header", "--no-annotate", "--quiet",
               "-o", os.path.join(tmp, "resolved.txt")]
        for extra in extras:
            cmd += ["--extra", extra]
        env = dict(os.environ, MACOSX_DEPLOYMENT_TARGET=MACOS_MIN) if "apple" in target else None
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    if proc.returncode == 0:
        return True, ""
    lines = [ln.strip() for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
    reason = next((ln for ln in lines if "has no" in ln or "no wheels" in ln or "not satisfiable" in ln), "")
    return False, (reason or " ".join(lines[-3:]))[:400]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pyproject", default=os.path.join(ROOT, "pyproject.toml"))
    ap.add_argument("--python", action="append", help="a Python version to check (default: every supported one)")
    ap.add_argument("--platform", action="append", choices=sorted(PLATFORMS), help="default: all of them")
    ap.add_argument("--extra", action="append", default=[], help="also install this extra (repeatable)")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    uv = shutil.which("uv")
    if uv is None:
        print("tools/check_wheels.py needs uv: pip install uv", file=sys.stderr)
        return 2
    pythons = args.python or supported_pythons(args.pyproject)
    platforms = args.platform or list(PLATFORMS)
    with tempfile.TemporaryDirectory() as tmp:
        numpy_only = os.path.join(tmp, "numpy.txt")
        with open(numpy_only, "w", encoding="utf-8") as f:
            f.write(numpy_requirement(args.pyproject) + "\n")
        combos = [(py, plat) for py in pythons for plat in platforms]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            baseline = dict(zip(combos, pool.map(lambda c: resolve(uv, numpy_only, c[0], PLATFORMS[c[1]]), combos)))
            todo = [c for c in combos if baseline[c][0]]
            results = dict(zip(todo, pool.map(
                lambda c: resolve(uv, args.pyproject, c[0], PLATFORMS[c[1]], tuple(args.extra)), todo)))
    gaps = 0
    width = max(len(p) for p in platforms)
    for py in pythons:
        for plat in platforms:
            if not baseline[(py, plat)][0]:
                print(f"skip  Python {py:<5} {plat:<{width}}  NumPy alone has no wheel here")
                continue
            ok, why = results[(py, plat)]
            gaps += not ok
            print(f"{'ok  ' if ok else 'GAP '}  Python {py:<5} {plat:<{width}}  {why}")
    checked = len(results)
    print(f"\n{checked} combinations resolved with wheels only: {checked - gaps} ok, {gaps} need a compiler"
          + (" (add an environment marker to the dependency in pyproject.toml)" if gaps else ""))
    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main())
