"""Code written against an earlier release keeps working: its public API is still here.

``tests/data/api/<version>.json`` (``tools/api_snapshot.py``, run with that release installed) lists
every public name of the release (the ``__all__`` of each documented module) and the shape of its
signature. For every name, the current code must keep:

* the name, public in the same module, and its kind (class, function, value, module);
* every parameter: positional ones at the same position, keyword ones under the same name;
* optional parameters optional, and any new parameter optional (or ``*args`` / ``**kwargs``).

Removing something on purpose, after deprecating it, means listing it in ``REMOVED`` with the
release that announced the deprecation.
"""

import importlib
import importlib.util
import json
import os

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "tests", "data", "api")
REMOVED: dict = {}  # "module:name" -> "deprecated in X.Y.Z, removed in X.Y.Z"

_spec = importlib.util.spec_from_file_location("_api_snapshot", os.path.join(ROOT, "tools", "api_snapshot.py"))
snapshot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(snapshot)

VERSIONS = sorted(f[:-5] for f in os.listdir(DATA) if f.endswith(".json"))


def signature_problems(old: list, new: list) -> list:
    """Ways a call that worked with signature ``old`` can fail with ``new`` (``[name, kind, has_default]``)."""
    problems = []
    by_name = {p[0]: p for p in new}
    new_kinds = {p[1] for p in new}
    old_pos = [p for p in old if p[1] in ("pos", "arg")]
    new_pos = [p for p in new if p[1] in ("pos", "arg")]
    for i, (name, kind, default) in enumerate(old_pos):
        if i >= len(new_pos):
            if "*" not in new_kinds:
                problems.append(f"positional parameter {i} ({name}) is gone")
            continue
        new_name, new_kind, new_default = new_pos[i]
        if kind == "arg" and new_name != name:
            problems.append(f"positional parameter {i} was {name}, is now {new_name}")
        elif default and not new_default:
            problems.append(f"parameter {name} lost its default")
    for name, kind, default in old:
        if kind not in ("arg", "kw"):
            continue
        p = by_name.get(name)
        if p is None or p[1] == "pos":
            if "**" not in new_kinds:
                problems.append(f"keyword {name}= is no longer accepted")
        elif default and not p[2]:
            problems.append(f"parameter {name} lost its default")
    for kind in ("*", "**"):
        if kind in {p[1] for p in old} and kind not in new_kinds:
            problems.append(f"{kind}{'args' if kind == '*' else 'kwargs'} are no longer accepted")
    old_names = {p[0] for p in old}
    for i, (name, kind, default) in enumerate(new):
        is_old_position = kind in ("pos", "arg") and i < len(old_pos)  # a renamed one is reported above
        if name not in old_names and kind in ("pos", "arg", "kw") and not default and not is_old_position:
            problems.append(f"new required parameter {name}")
    return problems


def test_signature_rules():
    s = [["x", "arg", False], ["axis", "arg", True], ["out", "kw", True]]
    assert signature_problems(s, s) == []
    assert signature_problems(s, s + [["keepdims", "kw", True]]) == []
    assert signature_problems(s, s + [["**", "**", False]]) == []
    assert signature_problems(s, s + [["dtype", "kw", False]]) == ["new required parameter dtype"]
    assert signature_problems(s, [s[1], s[0], s[2]]) == ["positional parameter 0 was x, is now axis",
                                                          "positional parameter 1 was axis, is now x"]
    assert signature_problems(s, [s[0], ["axis", "arg", False], s[2]]) == ["parameter axis lost its default",
                                                                          "parameter axis lost its default"]
    assert signature_problems(s, s[:2]) == ["keyword out= is no longer accepted"]
    assert signature_problems(s, s[:2] + [["kwargs", "**", False]]) == []
    assert signature_problems([["a", "pos", False]], [["b", "pos", False]]) == []  # positional-only: names are free
    assert signature_problems([["args", "*", False]], []) == ["*args are no longer accepted"]


@pytest.mark.parametrize("version", VERSIONS)
def test_public_api_of_an_earlier_release(version):
    with open(os.path.join(DATA, f"{version}.json"), encoding="utf-8") as f:
        snap = json.load(f)
    assert snap["axyvora"] == version
    problems = []
    for mod_name, names in snap["modules"].items():
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            problems.append(f"{mod_name}: cannot be imported ({exc})")
            continue
        public = set(getattr(mod, "__all__", ()))
        for name, old in names.items():
            key = f"{mod_name}:{name}"
            if key in REMOVED:
                continue
            if name not in public or not hasattr(mod, name):
                problems.append(f"{key}: no longer public")
                continue
            new = snapshot.describe(getattr(mod, name))
            if new["kind"] != old["kind"]:
                problems.append(f"{key}: was a {old['kind']}, is now a {new['kind']}")
            elif old.get("signature") is not None and new.get("signature") is not None:
                problems += [f"{key}: {p}" for p in signature_problems(old["signature"], new["signature"])]
    assert not problems, f"{len(problems)} incompatible changes since {version}:\n" + "\n".join(problems)


def test_there_is_a_snapshot_of_the_latest_release():
    import axyvora

    released = [v for v in VERSIONS if v <= axyvora.__version__.split("+")[0]]
    assert "0.3.0" in released
