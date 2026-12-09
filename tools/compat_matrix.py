"""Compatibility matrix of the optional dependencies, from PyPI's published metadata.

For every package named in ``pyproject.toml``'s numeric extras and every CPython version from the
project's minimum to the newest, this finds the newest release that declares support for that Python
(``requires_python``) *and* publishes a wheel it can install on each major platform, plus the NumPy
range that release requires. It also checks that each declared lower bound has a release with
wheels for the oldest supported Python, so the minimum is installable.

::

    python tools/compat_matrix.py                         # Markdown to stdout
    python tools/compat_matrix.py --json compat.json      # also the raw data
    python tools/compat_matrix.py --packages numba,jax    # a subset

Metadata says what installs; it does not say what works. The installed-environment test results
in ``docs/compatibility.md`` (lowest and newest versions, run through the test suite) are the other
half of the matrix. Needs network access to pypi.org; sends nothing but package names.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from typing import Optional

try:  # pip, build and twine all bring packaging along
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import parse_wheel_filename
    from packaging.version import InvalidVersion, Version
except ImportError:  # pragma: no cover
    sys.exit("tools/compat_matrix.py needs the 'packaging' library (pip install packaging)")

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None

PYTHONS = ["3.9", "3.10", "3.11", "3.12", "3.13", "3.14"]
EXTRAS = ("cpu", "compile", "gpu", "ml", "distributed", "symbolic")
#: platform -> substrings of a wheel's platform tag that install there
PLATFORMS = {
    "linux-x86_64": ("manylinux", "x86_64"),
    "linux-aarch64": ("manylinux", "aarch64"),
    "macos-arm64": ("macosx", "arm64"),
    "macos-x86_64": ("macosx", "x86_64"),
    "windows-amd64": ("win", "amd64"),
}


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "compat-matrix/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def project_requirements(path: str = "pyproject.toml") -> list:
    """One dict per requirement of the numeric extras: package, extra, specifier and marker (a
    package can appear more than once, with different markers)."""
    with open(path, "rb") as f:
        text = f.read()
    if tomllib is not None:
        extras = tomllib.loads(text.decode())["project"]["optional-dependencies"]
    else:  # crude fallback for Python < 3.11: `name = [ "req", ... ]`, possibly over several lines
        extras = {}
        for m in re.finditer(r'^(\w+) = \[(.*?)\]', text.decode(), re.M | re.S):
            extras[m.group(1)] = re.findall(r'"([^"]+)"', m.group(2))
    found = []
    for extra in EXTRAS:
        for item in extras.get(extra, []):
            req = Requirement(item)
            if req.name != "axyvora-ml":
                found.append({"package": req.name, "extra": extra, "spec": str(req.specifier),
                              "marker": str(req.marker) if req.marker else ""})
    return sorted(found, key=lambda q: q["package"])


def _wheel_fits(filename: str, python: str, platform: str) -> bool:
    try:
        _, _, _, tags = parse_wheel_filename(filename)
    except Exception:  # noqa: BLE001 - malformed names exist on PyPI
        return False
    cp = "cp" + python.replace(".", "")
    words = PLATFORMS[platform]
    for tag in tags:
        if tag.interpreter not in (cp, "py3", "py2.py3") and not (tag.abi == "abi3" and _abi3_ok(tag.interpreter,
                                                                                                  python)):
            continue
        if tag.platform == "any":
            return True
        plat = tag.platform.lower()
        if all(w in plat for w in words) or (platform.startswith("macos") and "universal2" in plat):
            return True
    return False


def _abi3_ok(interpreter: str, python: str) -> bool:
    m = re.match(r"cp3(\d+)", interpreter)
    return bool(m) and int(m.group(1)) <= int(python.split(".")[1])


def _allows(requires_python: Optional[str], python: str) -> bool:
    if not requires_python:
        return True
    try:
        return SpecifierSet(requires_python).contains(python + ".0", prereleases=True)
    except Exception:  # noqa: BLE001 - invalid metadata: be permissive, the wheel check decides
        return True


_CACHE: dict = {}


def survey(name: str, spec: str) -> dict:
    if name not in _CACHE:
        _CACHE[name] = _get(f"https://pypi.org/pypi/{name}/json")
    data = _CACHE[name]
    releases = []
    for text, files in data["releases"].items():
        try:
            v = Version(text)
        except InvalidVersion:
            continue
        files = [f for f in files if not f.get("yanked")]
        if v.is_prerelease or not files:
            continue
        releases.append((v, files))
    releases.sort(key=lambda r: r[0], reverse=True)
    allowed = SpecifierSet(spec) if spec else SpecifierSet()
    out: dict = {"package": name, "specifier": spec, "latest": str(releases[0][0]) if releases else None,
                 "latest_date": None, "pythons": {}}
    if releases:
        out["latest_date"] = min(f["upload_time"][:10] for f in releases[0][1])
    for python in PYTHONS:
        best = None
        for v, files in releases:
            if v not in allowed:
                continue
            requires = next((f.get("requires_python") for f in files if f.get("requires_python")), None)
            if not _allows(requires, python):
                continue
            wheels = [f["filename"] for f in files if f["filename"].endswith(".whl")]
            platforms = [p for p in PLATFORMS if any(_wheel_fits(w, python, p) for w in wheels)]
            has_sdist = any(f["packagetype"] == "sdist" for f in files)
            if platforms or has_sdist:  # what pip picks: the newest release allowed for this Python
                best = {"version": str(v), "platforms": platforms, "sdist_only": not platforms and has_sdist,
                        "requires_python": requires}
                break
        out["pythons"][python] = best
    # the lowest allowed release, for the oldest Python: is the declared minimum installable?
    lowest = next(((v, files) for v, files in reversed(releases) if v in allowed), None)
    if lowest:
        v, files = lowest
        wheels = [f["filename"] for f in files if f["filename"].endswith(".whl")]
        out["lowest"] = {"version": str(v), "python": PYTHONS[0],
                         "platforms": [p for p in PLATFORMS if any(_wheel_fits(w, PYTHONS[0], p) for w in wheels)]}
    newest = out["pythons"].get(PYTHONS[-1]) or next((out["pythons"][p] for p in reversed(PYTHONS)
                                                     if out["pythons"][p]), None)
    if newest:
        meta = _get(f"https://pypi.org/pypi/{name}/{newest['version']}/json")["info"]
        numpy = [r for r in (meta.get("requires_dist") or []) if re.match(r"numpy\b", r, re.I) and "extra" not in r]
        out["numpy"] = numpy[0][5:].strip(" ()") if numpy else "-"
    return out


def markdown(rows: list) -> str:
    lines = ["| package | extra | declared | " + " | ".join(f"Py {p}" for p in PYTHONS) + " | NumPy (newest) | "
             "latest release |", "|---|---|---|" + "---|" * len(PYTHONS) + "---|---|"]
    for r in rows:
        extra, spec, marker = r["extra"], r["spec"], r["marker"]
        cells = []
        for p in PYTHONS:
            info = r["pythons"].get(p)
            if info is None:
                cells.append("no")
            elif info["sdist_only"]:
                cells.append(f"{info['version']} (sdist only)")
            else:
                missing = [k for k in PLATFORMS if k not in info["platforms"]]
                cells.append(info["version"] + (f" (no {', '.join(missing)})" if missing else ""))
        declared = spec + (f"; {marker}" if marker else "")
        lines.append(f"| {r['package']} | {extra} | `{declared}` | " + " | ".join(cells) +
                     f" | {r.get('numpy', '')} | {r['latest']} ({r['latest_date']}) |")
    lines += ["", "Lowest allowed release and its wheels for Python " + PYTHONS[0] + ":", ""]
    for r in rows:
        low = r.get("lowest")
        if low:
            missing = [k for k in PLATFORMS if k not in low["platforms"]]
            lines.append(f"- {r['package']} {low['version']}: " +
                         ("wheels for every platform" if not missing else f"no wheel for {', '.join(missing)}"))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pyproject", default="pyproject.toml")
    ap.add_argument("--packages", help="comma-separated subset")
    ap.add_argument("--json", help="write the raw data here")
    args = ap.parse_args(argv)
    reqs = project_requirements(args.pyproject)
    if args.packages:
        wanted = set(args.packages.split(","))
        reqs = [q for q in reqs if q["package"] in wanted]
    rows = []
    for q in reqs:
        print(f"querying {q['package']} {q['spec']} ...", file=sys.stderr, flush=True)
        rows.append({**survey(q["package"], q["spec"]), **q})
    print(markdown(rows))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
