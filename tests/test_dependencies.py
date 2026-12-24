"""What ``pip install axyvora-ml`` installs (pyproject.toml), and that the code still needs only NumPy."""

import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EXTRAS = ("fast", "onnx", "grpc", "cpu", "compile", "ml", "distributed", "symbolic")


def _project() -> dict:
    tomllib = pytest.importorskip("tomllib") if sys.version_info >= (3, 11) else pytest.importorskip("tomli")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        return tomllib.load(f)["project"]


MACHINES = [("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "x86_64"), ("darwin", "arm64"),
            ("win32", "AMD64"), ("win32", "ARM64")]


def _selected(requirements: list, env: dict) -> dict:
    """``{name: {specifier, ...}}`` of the requirements whose markers hold in ``env``."""
    from packaging.requirements import Requirement

    chosen: dict = {}
    for item in requirements:
        req = Requirement(item)
        if req.marker is None or req.marker.evaluate(env):
            chosen.setdefault(req.name, set()).add(str(req.specifier))
    return chosen


def test_default_dependencies_are_numpy_and_the_cpu_extras():
    """The default install is NumPy plus the CPU extras' packages, minus some where they have no wheel
    (tools/check_wheels.py checks that part against PyPI): it never asks for a package, or a version,
    that the package's extra would not install on the same Python and platform."""
    pytest.importorskip("packaging")
    from packaging.requirements import Requirement

    project = _project()
    deps, extras = project["dependencies"], project["optional-dependencies"]
    from_extras = [r for e in DEFAULT_EXTRAS for r in extras[e]]
    assert {Requirement(r).name for r in deps} == {"numpy"} | {Requirement(r).name for r in from_extras}
    assert not any(Requirement(r).name.startswith("cupy") for r in deps)  # the GPU stays an extra
    assert extras["all"] == ["axyvora-ml[cpu,compile,ml,distributed,symbolic]"]  # older commands still work
    for minor in range(9, 17):
        for plat, mach in MACHINES:
            env = {"python_version": f"3.{minor}", "python_full_version": f"3.{minor}.0", "sys_platform": plat,
                   "platform_machine": mach, "os_name": "nt" if plat == "win32" else "posix", "extra": ""}
            default = _selected(deps, env)
            offered = _selected(from_extras, env)
            assert "numpy" in default, env
            for name, specs in default.items():
                if name != "numpy":
                    assert specs <= offered.get(name, set()), (name, specs, env)


def test_where_the_default_install_leaves_packages_out():
    """The exclusions documented in INSTALL.md, as the markers evaluate them."""
    pytest.importorskip("packaging")
    deps = _project()["dependencies"]

    def left_out(minor, plat, mach):
        env = {"python_version": f"3.{minor}", "python_full_version": f"3.{minor}.0", "sys_platform": plat,
               "platform_machine": mach, "os_name": "nt" if plat == "win32" else "posix", "extra": ""}
        mainstream = {**env, "python_version": "3.12", "python_full_version": "3.12.0", "sys_platform": "linux",
                      "platform_machine": "x86_64", "os_name": "posix"}
        return sorted(set(_selected(deps, mainstream)) - set(_selected(deps, env)))

    assert left_out(13, "linux", "x86_64") == []                     # everything on mainstream platforms
    assert left_out(13, "darwin", "arm64") == []
    assert left_out(15, "linux", "x86_64") == ["numexpr", "onnxruntime"]  # no wheels for 3.15 yet
    assert left_out(14, "darwin", "x86_64") == ["jax", "jaxlib", "numba", "onnxruntime"]
    assert left_out(13, "win32", "AMD64") == ["cython", "pythran"]  # they come with [compile]
    assert left_out(13, "win32", "ARM64") == ["cython", "grpcio", "jax", "jaxlib", "pythran"]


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


def test_onnx_runtime_is_used_without_its_telemetry(tmp_path):
    (tmp_path / "onnxruntime.py").write_text("import os\nSEEN = os.environ.get('ORT_DISABLE_TELEMETRY')\n")
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), os.path.join(ROOT, "src")])
    code = "from axyvora._onnxruntime import load; print(load().SEEN)"
    for setting, want in (({}, "1"), ({"ORT_DISABLE_TELEMETRY": "0"}, "0")):  # what the user sets is kept
        run = subprocess.run([sys.executable, "-c", code], env={**env, **setting}, capture_output=True, text=True)
        assert run.stdout.strip() == want, run.stderr
    package = pathlib.Path(ROOT, "src", "axyvora")
    statement = re.compile(r"^\s*(import|from) onnxruntime", re.MULTILINE)
    direct = [p.name for p in package.rglob("*.py") if statement.search(p.read_text(encoding="utf-8"))]
    assert direct == ["_onnxruntime.py"]
