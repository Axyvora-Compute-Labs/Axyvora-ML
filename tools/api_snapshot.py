"""Snapshot of the public API of an installed Axyvora ML: ``tests/data/api/<version>.json``.

Every name in the ``__all__`` of the modules ``tools/gen_api_reference.py`` documents, with its kind
and, for functions and classes, the shape of its signature: each parameter's name, kind and whether
it has a default. ``tests/test_api_compat.py`` checks that the current code keeps every one of them
compatible, so code written against that release keeps working. Run it with a *released* version
installed (the modules of this checkout that the release does not have are skipped)::

    /path/to/env/bin/python tools/api_snapshot.py          # writes tests/data/api/X.Y.Z.json
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import os
import sys
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "tests", "data", "api")

# kind codes: positional-only, positional-or-keyword, *args, keyword-only, **kwargs
_KINDS = {inspect.Parameter.POSITIONAL_ONLY: "pos", inspect.Parameter.POSITIONAL_OR_KEYWORD: "arg",
          inspect.Parameter.VAR_POSITIONAL: "*", inspect.Parameter.KEYWORD_ONLY: "kw",
          inspect.Parameter.VAR_KEYWORD: "**"}


def modules() -> list:
    """The documented modules, from tools/gen_api_reference.py of this checkout."""
    spec = importlib.util.spec_from_file_location("_gen_api_reference", os.path.join(HERE, "gen_api_reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return [m[0] for m in mod.MODULES]


def signature(obj: Any) -> Optional[list]:
    """``[[name, kind, has_default], ...]`` or None when Python cannot give a signature."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    return [[p.name, _KINDS[p.kind], p.default is not inspect.Parameter.empty] for p in sig.parameters.values()]


def describe(obj: Any) -> dict:
    if not inspect.isclass(obj) and type(obj).__module__ in ("typing", "types") and not inspect.isroutine(obj):
        return {"kind": "alias"}  # Union[...] and friends: what they are changed in Python 3.14
    if inspect.isclass(obj):
        return {"kind": "class", "signature": signature(obj)}
    if callable(obj):
        return {"kind": "function", "signature": signature(obj)}
    if inspect.ismodule(obj):
        return {"kind": "module"}
    return {"kind": "value"}


def snapshot() -> dict:
    out: dict = {}
    for name in modules():
        try:
            mod = importlib.import_module(name)
        except ImportError:  # a module this release does not have
            continue
        out[name] = {n: describe(getattr(mod, n)) for n in sorted(getattr(mod, "__all__", ())) if hasattr(mod, n)}
    return out


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=OUT, help="directory (default: tests/data/api)")
    args = parser.parse_args(argv)
    import axyvora

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{axyvora.__version__}.json")
    api = snapshot()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"axyvora": axyvora.__version__, "modules": api}, f, indent=None, separators=(",", ":"),
                  sort_keys=True)
        f.write("\n")
    print(f"{path}: {len(api)} modules, {sum(len(v) for v in api.values())} names, {os.path.getsize(path):,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
