"""What ``pip install axyvora-ml`` installs (pyproject.toml), and that the code still needs only NumPy."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EXTRAS = ("fast", "onnx", "grpc", "cpu", "compile", "ml", "distributed", "symbolic")


def _project() -> dict:
    tomllib = pytest.importorskip("tomllib") if sys.version_info >= (3, 11) else pytest.importorskip("tomli")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        return tomllib.load(f)["project"]


def test_default_dependencies_are_numpy_and_the_cpu_extras():
    project = _project()
    deps, extras = set(project["dependencies"]), project["optional-dependencies"]
    wanted = {"numpy>=1.23"}.union(*(extras[e] for e in DEFAULT_EXTRAS))
    compiled = {r for r in wanted if r.startswith(("cython", "pythran"))}  # left out on Windows by default
    assert compiled and deps == (wanted - compiled) | {f"{r}; sys_platform != 'win32'" for r in compiled}
    assert not any(r.startswith("cupy") for r in deps)  # the GPU stays an extra: it needs an NVIDIA driver
    assert extras["all"] == ["axyvora-ml[cpu,compile,ml,distributed,symbolic]"]  # older commands still work


BLOCKED = ("scipy", "onnx", "onnxruntime", "grpc", "numexpr", "bottleneck", "psutil", "numba", "Cython", "pythran",
           "jax", "jaxlib", "dask", "distributed", "xarray", "pandas", "sympy", "cupy")

ONLY_NUMPY = """
import importlib.abc, os, sys, tempfile
BLOCKED = set(sys.argv[1].split(","))

class Block(importlib.abc.MetaPathFinder):  # what an install with NumPy alone looks like
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"No module named {name!r} (blocked)")
        return None

sys.meta_path.insert(0, Block())
import axyvora as ax
import axyvora.nn as nn
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
opt = ax.optim.Adam(model.parameters(), lr=1e-2)
x, y = ax.randn(32, 4), ax.randn(32, 1)
for _ in range(3):
    opt.zero_grad()
    loss = ((model(x) - y) ** 2).mean()
    loss.backward()
    opt.step()
d = tempfile.mkdtemp()
ax.export(model, ax.randn(2, 4), os.path.join(d, "m.axm"))
out = ax.deploy.InferenceSession(os.path.join(d, "m.axm")).run(ax.randn(2, 4).numpy())
ax.onnx.export(model, ax.randn(2, 4), os.path.join(d, "m.onnx"))  # Axyvora's own protobuf writer
import axyvora.numeric as nx
assert nx.nansum([1.0, float("nan"), 2.0]) == 3.0  # falls back to NumPy
assert not [m for m in sys.modules if m.split(".")[0] in BLOCKED]
print("ok", ax.__version__, float(loss.item()) >= 0, os.path.getsize(os.path.join(d, "m.onnx")) > 0)
"""


def test_the_code_runs_with_numpy_alone():
    """``pip install --no-deps axyvora-ml numpy`` (or Homebrew's install) trains, exports and serves."""
    run = subprocess.run([sys.executable, "-c", ONLY_NUMPY, ",".join(BLOCKED)], capture_output=True, text=True,
                         timeout=300)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-3000:]
    assert run.stdout.strip().startswith("ok"), run.stdout
