"""Build the runtime-only distribution ``axyvora-runtime``.

The runtime package contains what is needed to *run* exported models and nothing used
only for training: tensors and op kernels (incl. int8), the graph executor and compiler,
``.axm`` loading (``ax.load_model`` / ``InferenceSession``), ONNX *export* of ``.axm``
files, the HTTP / gRPC model server, the viewer and the CLI. Which subpackages it leaves out
comes from the facet manifest (``src/axyvora/_facets.py``: every facet with ``runtime=False``,
plus ``RUNTIME_EXCLUDED_MODULES``), so a new facet is placed correctly without editing this file.

It installs the same ``axyvora`` import package, so install either ``axyvora-ml`` or
``axyvora-runtime`` in an environment, not both.

Run: python tools/build_runtime.py [--outdir dist] [--sdist]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src", "axyvora")


def _manifest():
    """Load ``_facets.py`` straight from the source tree (it imports only the standard library)."""
    spec = importlib.util.spec_from_file_location("_axyvora_facets", os.path.join(SRC, "_facets.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def excluded_paths() -> list:
    """Paths (relative to ``src/axyvora``, ``/``-separated) left out of the runtime package."""
    out = []
    for name in _manifest().runtime_excluded():
        rel = name.replace(".", "/")
        out.append(rel if os.path.isdir(os.path.join(SRC, *rel.split("/"))) else rel + ".py")
    return sorted(out)


#: training / research code left out of the runtime package (paths relative to src/axyvora)
EXCLUDE = excluded_paths()
#: package data the runtime package does not need (project templates for `axyvora init`)
EXCLUDE_DATA = ["_templates"]


def _version() -> str:
    text = open(os.path.join(SRC, "_version.py"), encoding="utf-8").read()
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def stage(dest: str) -> list:
    """Copy the runtime subset of the package into ``dest/src/axyvora``; returns the copied files."""
    target = os.path.join(dest, "src", "axyvora")
    skip = set(EXCLUDE) | set(EXCLUDE_DATA)
    copied = []
    for dirpath, dirnames, files in os.walk(SRC):
        rel_dir = os.path.relpath(dirpath, SRC).replace(os.sep, "/")
        rel_dir = "" if rel_dir == "." else rel_dir
        prefix = rel_dir + "/" if rel_dir else ""
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and prefix + d not in skip)
        for f in sorted(files):
            rel = prefix + f  # always "/"-separated, so it compares with EXCLUDE on Windows too
            if f.endswith(".pyc") or rel in skip:
                continue
            os.makedirs(os.path.join(target, *rel_dir.split("/")) if rel_dir else target, exist_ok=True)
            shutil.copy2(os.path.join(dirpath, f), os.path.join(target, *rel.split("/")))
            copied.append(rel)
    with open(os.path.join(target, "_flavor.py"), "w", encoding="utf-8") as fh:
        fh.write('"""Which distribution this is (written by tools/build_runtime.py)."""\n\nFLAVOR = "runtime"\n')
    return copied


def _shared_metadata() -> dict:
    """Metadata blocks copied verbatim from the main pyproject.toml, so both packages always agree."""
    text = open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()

    def grab(pattern: str) -> str:
        m = re.search(pattern, text, flags=re.M | re.S)
        if not m:
            raise RuntimeError(f"pyproject.toml: cannot find {pattern!r}")
        return m.group(0).strip()

    return {"requires_python": grab(r"^requires-python = .*?$"), "license": grab(r"^license = .*?$"),
            "authors": grab(r"^authors = \[.*?\]$"), "classifiers": grab(r"^classifiers = \[.*?^\]"),
            "urls": grab(r"^\[project\.urls\]\n.*?(?=^\[|\Z)")}


PYPROJECT = """[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "axyvora-runtime"
version = "{version}"
description = "Axyvora ML inference runtime: run, optimise, serve and view exported .axm models with NumPy only."
readme = "README.md"
{requires_python}
{license}
license-files = ["LICENSE", "NOTICE"]
{authors}
keywords = ["inference", "model-serving", "onnx", "numpy", "deep-learning"]
{classifiers}
dependencies = ["numpy>=1.23"]

[project.optional-dependencies]
grpc = ["grpcio>=1.50"]
cuda = ["cupy-cuda12x>=13"]

[project.scripts]
axyvora = "axyvora.cli:main"

{urls}

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
axyvora = ["py.typed", "supplychain/*.tmpl"]
"""

README = """# axyvora-runtime

The inference runtime of [Axyvora ML](https://github.com/Axyvora-Compute-Labs/Axyvora-ML). It loads and runs exported
`.axm` models (`axyvora.load_model`), optimises them, serves them over HTTP and gRPC (`axyvora serve`), shows
them in the graph viewer (`axyvora view`) and converts them to ONNX, with NumPy as its only dependency.

```bash
pip install "{releases}/download/v{version}/axyvora_runtime-{version}-py3-none-any.whl"
axyvora serve model=model.axm --host 0.0.0.0 --port 8080
```

```python
import axyvora as ax

session = ax.load_model("model.axm")
outputs = session.run(inputs)
```

Training APIs (`axyvora.nn`, `optim`, `data`, `train`, `llm`, ...) are not included: train and export
models with the full `axyvora-ml` package, from the same [releases page]({releases}). Both install the
same `axyvora` import package, so install one of them per environment, not both.
"""


def _releases_url() -> str:
    """``[project.urls] Releases`` of the main pyproject.toml: where the wheels are published."""
    text = open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()
    m = re.search(r'^Releases = "([^"]+)"', text, flags=re.M)
    if not m:
        raise RuntimeError("pyproject.toml: [project.urls] has no Releases link")
    return m.group(1).rstrip("/")


def build(outdir: str, sdist: bool = False) -> str:
    """Build the wheel (and, with ``sdist``, the source distribution) into ``outdir``; returns the wheel path."""
    with tempfile.TemporaryDirectory() as tmp:
        stage(tmp)
        with open(os.path.join(tmp, "pyproject.toml"), "w", encoding="utf-8") as f:
            f.write(PYPROJECT.format(version=_version(), **_shared_metadata()))
        with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as f:
            f.write(README.format(version=_version(), releases=_releases_url()))
        for name in ("LICENSE", "NOTICE"):
            shutil.copy(os.path.join(ROOT, name), os.path.join(tmp, name))
        os.makedirs(outdir, exist_ok=True)
        kinds = ["--wheel", "--sdist"] if sdist else ["--wheel"]
        proc = subprocess.run([sys.executable, "-m", "build", *kinds, "--outdir", os.path.abspath(outdir), tmp],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"building axyvora-runtime failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    wheels = sorted(f for f in os.listdir(outdir) if f.startswith("axyvora_runtime-") and f.endswith(".whl"))
    return os.path.join(outdir, wheels[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the axyvora-runtime distribution.")
    parser.add_argument("--outdir", default=os.path.join(ROOT, "dist"))
    parser.add_argument("--sdist", action="store_true", help="also build the source distribution")
    args = parser.parse_args()
    print(build(args.outdir, sdist=args.sdist))
