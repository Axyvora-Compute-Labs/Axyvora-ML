"""Build the runtime-only wheel ``axyvora-runtime``.

The runtime package contains what is needed to *run* exported models and nothing used
only for training: tensors and op kernels (incl. int8), the graph executor and compiler,
``.axm`` loading (``ax.load_model`` / ``InferenceSession``), ONNX *export* of ``.axm``
files, the HTTP / gRPC model server and the CLI. It omits ``nn``, ``optim``, ``data``,
``train``, ``ml``, ``llm`` and the other training / research packages, and the ONNX
*importer* (convert ``.onnx`` files to ``.axm`` with the full package).

It installs the same ``axyvora`` import package, so install either ``axyvora-ml`` or
``axyvora-runtime`` in an environment, not both.

Run: python tools/build_runtime.py [--outdir dist]
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src", "axyvora")

#: training / research code left out of the runtime package (paths relative to src/axyvora)
EXCLUDE = [
    "nn", "optim", "data", "ml", "utils", "llm", "finetune", "tracking", "distributions", "recommender",
    "distributed", "train.py", "metrics.py", "quantization.py", "explain.py", "privacy.py", "amp.py", "ode.py",
    "onnx/importer.py", "tune.py",
]


def _version() -> str:
    text = open(os.path.join(SRC, "_version.py"), encoding="utf-8").read()
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def stage(dest: str) -> list[str]:
    """Copy the runtime subset of the package into ``dest/src/axyvora``; returns the copied files."""
    target = os.path.join(dest, "src", "axyvora")
    copied = []
    for dirpath, dirnames, files in os.walk(SRC):
        rel_dir = os.path.relpath(dirpath, SRC)
        rel_dir = "" if rel_dir == "." else rel_dir
        dirnames[:] = [d for d in dirnames if d != "__pycache__" and os.path.join(rel_dir, d) not in EXCLUDE]
        for f in files:
            rel = os.path.join(rel_dir, f)
            if f.endswith((".pyc",)) or rel in EXCLUDE:
                continue
            os.makedirs(os.path.join(target, rel_dir), exist_ok=True)
            shutil.copy2(os.path.join(dirpath, f), os.path.join(target, rel))
            copied.append(rel)
    with open(os.path.join(target, "_flavor.py"), "w", encoding="utf-8") as fh:
        fh.write('"""Which distribution this is (written by tools/build_runtime.py)."""\n\nFLAVOR = "runtime"\n')
    return copied


PYPROJECT = """[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "axyvora-runtime"
version = "{version}"
description = "Axyvora ML inference runtime: run and serve exported .axm models with NumPy only."
readme = "README.md"
requires-python = ">=3.9"
license = "Apache-2.0"
dependencies = ["numpy>=1.23"]

[project.optional-dependencies]
grpc = ["grpcio>=1.50"]
cuda = ["cupy-cuda12x>=13"]

[project.scripts]
axyvora = "axyvora.cli:main"

[tool.setuptools.packages.find]
where = ["src"]
"""

README = """# axyvora-runtime

The inference runtime of [Axyvora ML](https://github.com/vishwas1234567/Axyvora-ML): load and run exported
`.axm` models (`axyvora.load_model`), optimise them, serve them over HTTP / gRPC (`axyvora serve`), and
convert them to ONNX — with NumPy as the only dependency. Training APIs (`axyvora.nn`, `optim`, `data`, ...)
are not included; export models with the full `axyvora-ml` package.
"""


def build(outdir: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        stage(tmp)
        with open(os.path.join(tmp, "pyproject.toml"), "w", encoding="utf-8") as f:
            f.write(PYPROJECT.format(version=_version()))
        with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as f:
            f.write(README)
        shutil.copy(os.path.join(ROOT, "LICENSE"), os.path.join(tmp, "LICENSE"))
        os.makedirs(outdir, exist_ok=True)
        subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", os.path.abspath(outdir), tmp],
                       check=True, capture_output=True)
    wheels = sorted(f for f in os.listdir(outdir) if f.startswith("axyvora_runtime-") and f.endswith(".whl"))
    return os.path.join(outdir, wheels[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=os.path.join(ROOT, "dist"))
    print(build(parser.parse_args().outdir))
