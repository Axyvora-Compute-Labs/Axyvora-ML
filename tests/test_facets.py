"""The facet contract: every subpackage is declared once, in ``_facets.py``, and is complete.

When you add a facet (``python tools/new_facet.py``), these tests tell you what is still missing:
the manifest entry, the editor-visible import, the API reference, tests, or a guide.
"""

import ast
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

import axyvora as ax
from axyvora import _facets

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src", "axyvora")
NAMES = [f.name for f in _facets.FACETS]


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_manifest_is_well_formed():
    assert len(NAMES) == len(set(NAMES)), "a facet is declared twice"
    for f in _facets.FACETS:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", f.name), f.name
        assert f.area in _facets.AREAS, f"{f.name}: unknown area {f.area!r}"
        assert f.summary and not f.summary.endswith("."), f"{f.name}: one-line summary without a final period"
        assert all(isinstance(m, str) and why for m, why in f.optional), f.name
        path = os.path.join(SRC, f.name)
        assert os.path.isdir(path) or os.path.isfile(path + ".py"), f"{f.name}: no module or package"
    assert set(_facets.by_area()) == set(_facets.AREAS.values())


def test_every_public_module_is_a_facet_or_internal():
    def is_module(n):
        return n.endswith(".py") or os.path.isfile(os.path.join(SRC, n, "__init__.py"))

    names = [n for n in os.listdir(SRC) if not n.startswith(("_", ".")) and is_module(n)]
    found = {n[:-3] if n.endswith(".py") else n for n in names}
    undeclared = found - set(NAMES) - set(_facets.INTERNAL)
    assert not undeclared, f"add these to src/axyvora/_facets.py (FACETS or INTERNAL): {sorted(undeclared)}"
    assert not set(NAMES) & set(_facets.INTERNAL)


def test_package_lists_come_from_the_manifest():
    assert ax._LAZY_SUBPACKAGES == _facets.lazy_names()
    assert ax.RUNTIME_EXCLUDED == _facets.runtime_excluded()
    eager = [f.name for f in _facets.FACETS if not f.lazy]
    assert all(n in sys.modules[ax.__name__].__dict__ for n in eager), "eager facets are imported by axyvora"
    assert set(_facets.lazy_names()) <= set(dir(ax))


_THIRD_PARTY_ON_IMPORT = r"""
import importlib, json, os, sys, sysconfig
paths = sysconfig.get_paths()
stdlib = tuple(os.path.normcase(os.path.realpath(paths[k])) for k in ("stdlib", "platstdlib"))


def third_party(names):
    found = set()
    for name in names:
        top = name.split(".")[0]
        path = getattr(sys.modules[name], "__file__", None)
        # no __file__: built in; sys.stdlib_module_names: Windows keeps standard extension modules in DLLs
        if top in ("axyvora", "numpy") or not path or top in getattr(sys, "stdlib_module_names", ()):
            continue
        path = os.path.normcase(os.path.realpath(path))
        if "site-packages" in path or "dist-packages" in path or not path.startswith(stdlib):
            found.add(top)
    return sorted(found)


report = {}
before = set(sys.modules)
import axyvora
report["axyvora"] = third_party(set(sys.modules) - before)
for facet in sys.argv[1:]:  # each facet is charged with what it imports beyond the ones before it
    before = set(sys.modules)
    importlib.import_module("axyvora." + facet)
    report["axyvora." + facet] = third_party(set(sys.modules) - before)
print(json.dumps(report))
"""


@pytest.fixture(scope="module")
def third_party_on_import():
    """What ``import axyvora`` and then each facet import loads beyond NumPy and the standard library,
    in a fresh interpreter (so with every optional package that happens to be installed)."""
    run = subprocess.run([sys.executable, "-c", _THIRD_PARTY_ON_IMPORT, *NAMES], capture_output=True, text=True,
                         timeout=300, env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")})
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_import_axyvora_loads_numpy_and_the_standard_library_only(third_party_on_import):
    """Optional packages are imported where they are used, never by ``import axyvora``: SciPy's
    ``special`` module alone takes 0.2 s, more than the rest of ``import axyvora`` (0.1 s)."""
    assert third_party_on_import["axyvora"] == [], "import them on first use"


def test_importing_a_facet_loads_no_optional_package(third_party_on_import):
    """Importing a facet is cheap too: Numba (0.3 s), SciPy and the other optional libraries load when
    a backend or function that needs them first runs (``axyvora.numeric`` took 0.22 s, now 0.01 s)."""
    loaded = {k: v for k, v in third_party_on_import.items() if k != "axyvora" and v}
    assert not loaded, f"import these on first use: {loaded}"


def test_editors_see_every_lazy_facet():
    """``if TYPE_CHECKING: from . import (...)`` in __init__.py is what autocompletion reads."""
    tree = ast.parse(open(os.path.join(SRC, "__init__.py"), encoding="utf-8").read())
    block = next(n for n in tree.body if isinstance(n, ast.If) and getattr(n.test, "id", None) == "TYPE_CHECKING")
    imported = {a.name for n in block.body if isinstance(n, ast.ImportFrom) and n.module is None and n.level == 1
                for a in n.names}
    missing = set(_facets.lazy_names()) - imported
    assert not missing, f"add to the TYPE_CHECKING import in src/axyvora/__init__.py: {sorted(missing)}"


@pytest.mark.parametrize("name", NAMES)
def test_facet_imports_and_documents_its_api(name):
    mod = importlib.import_module(f"axyvora.{name}")
    assert (mod.__doc__ or "").strip(), f"axyvora.{name} needs a module docstring"
    assert isinstance(getattr(mod, "__all__", None), (list, tuple)) and mod.__all__, f"axyvora.{name}: __all__"
    missing = [n for n in mod.__all__ if not hasattr(mod, n)]
    assert not missing, f"axyvora.{name}.__all__ names missing objects: {missing}"


def test_every_facet_is_in_the_api_reference():
    listed = {m for m, _, _ in _load_tool("gen_api_reference").MODULES}
    missing = [n for n in NAMES if f"axyvora.{n}" not in listed and n != "ops"]  # ops: documented as `axyvora`
    assert not missing, f"add to MODULES in tools/gen_api_reference.py: {missing}"


def test_every_facet_has_tests():
    text = "\n".join(open(os.path.join(ROOT, "tests", f), encoding="utf-8").read()
                     for f in os.listdir(os.path.join(ROOT, "tests")) if f.endswith(".py"))
    untested = [n for n in NAMES
                if not re.search(rf"(axyvora\.{n}\b|ax\.{n}\b|from axyvora import [^\n]*\b{n}\b|import axyvora\.{n}\b)",
                                 text)]
    assert not untested, f"no test file uses these facets: {untested}"


def test_every_facet_has_a_guide_that_mentions_it():
    for f in _facets.FACETS:
        assert f.guide, f"{f.name}: set guide= to the docs page that documents it"
        path = os.path.join(ROOT, "docs", f.guide)
        assert os.path.isfile(path), f"{f.name}: docs/{f.guide} does not exist"
        assert f.name in open(path, encoding="utf-8").read(), f"docs/{f.guide} never mentions {f.name!r}"


def test_runtime_wheel_follows_the_manifest():
    build_runtime = _load_tool("build_runtime")
    for f in _facets.FACETS:
        rel = f.name if os.path.isdir(os.path.join(SRC, f.name)) else f.name + ".py"
        assert (rel in build_runtime.EXCLUDE) == (not f.runtime), f.name
    assert "onnx/importer.py" in build_runtime.EXCLUDE
