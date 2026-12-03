"""Add a new facet (subpackage) to Axyvora ML, wired in everywhere it has to be.

    python tools/new_facet.py anomaly --area paradigms --summary "anomaly detection: isolation forests and scores"
    python tools/new_facet.py serving_ext --area deploy --summary "..." --package --runtime

Writes:

* ``src/axyvora/<name>.py`` (or ``<name>/__init__.py`` with ``--package``): docstring, ``__all__`` and a
  first function to replace;
* ``tests/test_<name>.py``: a first test;
* ``docs/<name>.md``: the guide, added to the docs navigation in ``mkdocs.yml``.

Registers the facet in ``src/axyvora/_facets.py`` (the manifest: lazy import, runtime wheel, capability
map), in the ``TYPE_CHECKING`` import of ``src/axyvora/__init__.py`` (editor autocompletion) and in
``tools/gen_api_reference.py``, then regenerates ``API_REFERENCE.md``. Afterwards
``pytest tests/test_facets.py tests/test_<name>.py`` passes; replace the placeholders and go.
``docs/extending.md`` explains the conventions.
"""

from __future__ import annotations

import argparse
import json
import keyword
import os
import re
import subprocess
import sys
from typing import Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MARKER = "    # -- tools/new_facet.py inserts new facets above this line"


def _read(root: str, rel: str) -> str:
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return f.read()


def _write(root: str, rel: str, text: str, new: bool = False) -> None:
    path = os.path.join(root, rel)
    if new and os.path.exists(path):
        raise FileExistsError(f"{rel} already exists")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _areas(root: str) -> list:
    block = re.search(r"^AREAS = \{(.*?)^\}", _read(root, "src/axyvora/_facets.py"), flags=re.M | re.S)
    return re.findall(r'^\s*"(\w+)":', block.group(1), flags=re.M)


def _title(name: str) -> str:
    return " ".join(w.capitalize() for w in name.split("_"))


MODULE = '''"""{title}: {summary}.

Replace this docstring with what the facet offers and a short example; ``docs/{name}.md`` is its guide.
"""

from __future__ import annotations

import numpy as np

__all__ = ["describe"]


def describe(x) -> dict:
    """Placeholder: summary statistics of ``x``. Replace with the facet's first real function."""
    a = np.asarray(x, dtype=np.float64)
    return {{"n": int(a.size), "mean": float(a.mean()) if a.size else float("nan")}}
'''

TEST = '''"""Tests for ``axyvora.{name}``."""

import numpy as np

import axyvora as ax


def test_describe():
    assert ax.{name}.describe(np.arange(4.0)) == {{"n": 4, "mean": 1.5}}
'''

GUIDE = '''# {title}

`axyvora.{name}`: {summary}.

```python
import axyvora as ax

ax.{name}.describe([1.0, 2.0, 3.0, 4.0])   # {{'n': 4, 'mean': 2.5}}
```

Replace this page with the facet's guide: what problem it solves, a minimal example, the main
options, the optional dependencies, and the known limits.
'''


def create(name: str, area: str, summary: str, root: str = ROOT, package: bool = False, runtime: bool = False,
           regenerate: bool = True) -> list:
    """Create and register the facet ``name``; returns the files written or changed."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or keyword.iskeyword(name):
        raise ValueError(f"{name!r} is not a valid facet name (lower case letters, digits and _)")
    facets_src = _read(root, "src/axyvora/_facets.py")
    if re.search(rf'^\s*Facet\("{name}",', facets_src, flags=re.M) or os.path.exists(
            os.path.join(root, "src", "axyvora", name)) or os.path.exists(os.path.join(root, "src", "axyvora",
                                                                                         name + ".py")):
        raise ValueError(f"axyvora.{name} already exists")
    if area not in _areas(root):
        raise ValueError(f"unknown area {area!r}; choose one of {_areas(root)}")
    summary = summary.strip().rstrip(".")
    if not summary:
        raise ValueError("give a one-line --summary")
    title = _title(name)
    changed = []

    module_rel = f"src/axyvora/{name}/__init__.py" if package else f"src/axyvora/{name}.py"
    _write(root, module_rel, MODULE.format(name=name, title=title, summary=summary), new=True)
    _write(root, f"tests/test_{name}.py", TEST.format(name=name), new=True)
    _write(root, f"docs/{name}.md", GUIDE.format(name=name, title=title, summary=summary), new=True)
    changed += [module_rel, f"tests/test_{name}.py", f"docs/{name}.md"]

    # 1. the manifest
    if MARKER not in facets_src:
        raise RuntimeError(f"src/axyvora/_facets.py: marker line not found: {MARKER.strip()!r}")
    flags = ", runtime=True" if runtime else ""
    entry = f'    Facet("{name}", "{area}", {json.dumps(summary, ensure_ascii=False)}{flags}, guide="{name}.md"),\n'
    if len(entry) > LINE_LENGTH + 1:  # keep ruff's line length: one string literal per line
        literal = _literal_lines(summary, " " * 10, LINE_LENGTH - 1)
        options = ("runtime=True, " if runtime else "") + f'guide="{name}.md"'
        entry = f'    Facet("{name}", "{area}",\n{literal},\n          {options}),\n'
    _write(root, "src/axyvora/_facets.py", facets_src.replace(MARKER, entry + MARKER, 1))
    changed.append("src/axyvora/_facets.py")

    # 2. editor autocompletion: the TYPE_CHECKING `from . import (...)` block, kept sorted
    init = _read(root, "src/axyvora/__init__.py")
    m = re.search(r"^if TYPE_CHECKING:.*?\n    from \. import \(\n(.*?)^    \)\n", init, flags=re.M | re.S)
    if not m:
        raise RuntimeError("src/axyvora/__init__.py: TYPE_CHECKING import block not found")
    names = sorted({ln.strip().rstrip(",") for ln in m.group(1).splitlines() if ln.strip()} | {name})
    block = "".join(f"        {n},\n" for n in names)
    _write(root, "src/axyvora/__init__.py", init[:m.start(1)] + block + init[m.end(1):])
    changed.append("src/axyvora/__init__.py")

    # 3. the API reference generator
    gen = _read(root, "tools/gen_api_reference.py")
    end = re.search(r"^MODULES = \[\n.*?^\]", gen, flags=re.M | re.S)
    if not end:
        raise RuntimeError("tools/gen_api_reference.py: MODULES list not found")
    upper = summary[:1].upper() + summary[1:]
    line = f'    ("axyvora.{name}", {json.dumps(upper, ensure_ascii=False)}, None),\n'
    if len(line) > LINE_LENGTH + 1:
        line = f'    ("axyvora.{name}",\n{_literal_lines(upper, " " * 5, LINE_LENGTH - 1)},\n     None),\n'
    _write(root, "tools/gen_api_reference.py", gen[:end.end() - 1] + line + gen[end.end() - 1:])
    changed.append("tools/gen_api_reference.py")

    # 4. docs navigation: append to the "Guides" section of mkdocs.yml
    if os.path.exists(os.path.join(root, "mkdocs.yml")):
        mk = _read(root, "mkdocs.yml")
        guides = re.search(r"^  - Guides:\n((?:      - .*\n)+)", mk, flags=re.M)
        if guides:
            mk = mk[:guides.end()] + f"      - {title}: {name}.md\n" + mk[guides.end():]
            _write(root, "mkdocs.yml", mk)
            changed.append("mkdocs.yml")

    if regenerate:
        subprocess.run([sys.executable, os.path.join(root, "tools", "gen_api_reference.py")], check=True,
                       capture_output=True, cwd=root)
        changed.append("API_REFERENCE.md")
    return changed


LINE_LENGTH = 120  # ruff's line-length for this repository


def _literal_lines(text: str, indent: str, width: int) -> str:
    """``text`` as adjacent double-quoted string literals, one per line, each line at most ``width`` long."""
    lines, current = [], ""
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        if current and len(indent) + len(json.dumps(candidate + " ", ensure_ascii=False)) > width:
            lines.append(current + " ")
            current = word
        else:
            current = candidate
    lines.append(current)
    return "\n".join(indent + json.dumps(part, ensure_ascii=False) for part in lines)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Add a new facet (subpackage) to Axyvora ML.")
    parser.add_argument("name", help="import name: axyvora.<name>")
    parser.add_argument("--area", required=True, help="capability area, e.g. paradigms, deploy, platform")
    parser.add_argument("--summary", required=True, help="one line, shown by `axyvora info --facets`")
    parser.add_argument("--package", action="store_true", help="create a package directory instead of a module")
    parser.add_argument("--runtime", action="store_true", help="ship it in the inference-only axyvora-runtime wheel")
    parser.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--no-regenerate", action="store_true", help="do not regenerate API_REFERENCE.md")
    args = parser.parse_args(argv)
    try:
        changed = create(args.name, args.area, args.summary, args.root, args.package, args.runtime,
                         regenerate=not args.no_regenerate)
    except (ValueError, FileExistsError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("\n".join(f"  {c}" for c in changed))
    print(f"\nnext: add `{args.name}` to the Capabilities table in README.md, run\n"
          f"      pytest tests/test_facets.py tests/test_readme.py tests/test_{args.name}.py,\n"
          "      then replace the placeholders in the module, its test and its guide")
    return 0


if __name__ == "__main__":
    sys.exit(main())
