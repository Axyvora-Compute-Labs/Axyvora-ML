"""The runtime-only wheel (tools/build_runtime.py): builds, contains no training code, and runs and
serves a model exported by the full package without it."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora.quantization import quantize

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
pytestmark = pytest.mark.skipif(importlib.util.find_spec("build") is None,
                                reason="needs the `build` package (pip install build) to build the wheel")


@pytest.fixture(scope="module")
def runtime_wheel(tmp_path_factory):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    try:
        import build_runtime
    finally:
        sys.path.pop(0)
    return build_runtime.build(str(tmp_path_factory.mktemp("dist")))


def _run_isolated(site_dir, code):
    """Run ``code`` with only the extracted wheel and NumPy importable (no editable axyvora, no site hooks)."""
    numpy_parent = os.path.dirname(os.path.dirname(np.__file__))
    prelude = f"import sys; sys.path[:0] = [{site_dir!r}, {numpy_parent!r}]\n"
    return subprocess.run([sys.executable, "-S", "-c", prelude + code], capture_output=True, text=True, timeout=120)


def _releases_url(wheel):
    """The Releases link in the wheel's METADATA, which the import errors point to."""
    zf = zipfile.ZipFile(wheel)
    text = zf.read(next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))).decode()
    return next(ln.split(",", 1)[1].strip() for ln in text.splitlines() if ln.startswith("Project-URL: Releases,"))


def test_wheel_contents(runtime_wheel):
    names = zipfile.ZipFile(runtime_wheel).namelist()
    assert "axyvora/deploy.py" in names and "axyvora/ops/quant.py" in names and "axyvora/serving/server.py" in names
    assert "axyvora/_flavor.py" in names and "axyvora/onnx/export.py" in names
    assert "axyvora/viewer/__init__.py" in names and "axyvora/viewer/_template.py" in names
    for absent in ("axyvora/nn/", "axyvora/optim/", "axyvora/data/", "axyvora/train.py", "axyvora/llm/",
                   "axyvora/quantization.py", "axyvora/onnx/importer.py", "axyvora/tune.py",
                   "axyvora/rl.py", "axyvora/gnn.py", "axyvora/distill.py", "axyvora/federated.py",
                   "axyvora/scaffold.py", "axyvora/_templates/", "axyvora/usecases/"):
        assert not any(n.startswith(absent) for n in names), absent
    for present in ("axyvora/plugins.py", "axyvora/_facets.py", "axyvora/__main__.py", "axyvora/py.typed"):
        assert present in names, present
    meta = next(n for n in names if n.endswith("METADATA"))
    text = zipfile.ZipFile(runtime_wheel).read(meta).decode()
    assert "Name: axyvora-runtime" in text and "Requires-Dist: numpy" in text
    deps = [ln for ln in text.splitlines() if ln.startswith("Requires-Dist:") and "extra ==" not in ln]
    assert len(deps) == 1, deps
    assert "License-File: NOTICE" in text and "Project-URL: Source" in text and "Classifier: Typing :: Typed" in text
    ep = next(n for n in names if n.endswith("entry_points.txt"))
    assert "axyvora = axyvora.cli:main" in zipfile.ZipFile(runtime_wheel).read(ep).decode()


def test_runtime_runs_and_serves_exported_model(runtime_wheel, tmp_path):
    site_dir = tmp_path / "site"
    zipfile.ZipFile(runtime_wheel).extractall(site_dir)
    ax.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.BatchNorm2d(4), nn.GELU(), nn.Flatten(),
                          nn.Linear(4 * 6 * 6, 16), nn.LayerNorm(16), nn.ReLU(), nn.Linear(16, 3)).eval()
    qmodel = quantize(model, dtype="int8")
    x = np.random.default_rng(0).standard_normal((2, 1, 6, 6)).astype(np.float32)
    path = str(tmp_path / "m.axm")
    ax.export(qmodel, ax.tensor(x[:1]), dynamic_batch=True).save(path)
    with ax.no_grad():
        expected = qmodel(ax.tensor(x)).numpy()
    np.save(tmp_path / "x.npy", x)

    code = f"""
import json, numpy as np, axyvora as ax
assert ax.FLAVOR == "runtime"
x = np.load({str(tmp_path / 'x.npy')!r})
sess = ax.load_model({path!r}, optimize=True)
y = sess.run(x)
y = y[0] if isinstance(y, (list, tuple)) else y
from axyvora.serving import ModelServer, ModelClient
with ModelServer({{"m": {path!r}}}, port=0) as srv:
    served = ModelClient(srv.url).predict("m", x[:1])["output"]
from axyvora.cli import main
main(["inspect", {path!r}])
from axyvora.cli import build_parser
commands = build_parser()._subparsers._group_actions[0].choices
assert "init" not in commands and "serve" in commands and "view" in commands  # no project templates at runtime
main(["info", "--facets"])
from axyvora import onnx
onnx_bytes = onnx.export({path!r})
n_onnx = len(onnx_bytes)
from axyvora.viewer import load_graph, to_html
g = load_graph({path!r}, profile=2)
html = to_html(g) + to_html(load_graph(onnx_bytes, name="m.onnx"))
viewer = [len(g.nodes), sum("profile_ms" in n for n in g.nodes), html.count("axv-data")]
errs = []
for mod in ("axyvora.nn", "axyvora.optim", "axyvora.onnx.importer", "axyvora.tune", "axyvora.scaffold"):
    try:
        __import__(mod)
    except ModuleNotFoundError as e:
        errs.append(str(e))
try:
    ax.Linear
except ModuleNotFoundError as e:
    errs.append(str(e))
from axyvora import vectordb, watermark, energy, rag
store = vectordb.VectorStore(4)
store.add(np.eye(4), ids=list("abcd"))
assert store.search(np.array([0, 1, 0, 0.1]), 1)[0][0] == "b"
assert watermark.TextWatermark(100, "k").detect([1, 2, 3, 4])["tokens"] == 3
with energy.track() as t:
    sum(range(1000))
assert t.method in ("estimate", "rapl", "rapl+nvml", "nvml+estimate", "nvml")
assert rag.chunk_text("a b c. d e f.", 6, 2)
names = dir(ax)
assert "load_model" in names and "viewer" in names and not set(["Linear", "Trainer", "tune", "nn"]) & set(names)
import sys
print("RESULT" + json.dumps({{"y": np.asarray(y).tolist(), "served": np.asarray(served).tolist(), "n_onnx": n_onnx,
       "viewer": viewer, "errs": errs,
       "file": ax.__file__, "loaded": sorted(m for m in sys.modules if m.startswith("axyvora."))}}))
"""
    proc = _run_isolated(str(site_dir), code)
    assert proc.returncode == 0, proc.stderr[-3000:]
    res = json.loads(proc.stdout.split("RESULT", 1)[1])
    assert res["file"].startswith(str(site_dir))
    np.testing.assert_allclose(np.array(res["y"]), expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.array(res["served"]), expected[:1], rtol=1e-4, atol=1e-5)
    assert res["n_onnx"] > 0 and "Int8Linear" in proc.stdout
    n_nodes, n_profiled, n_pages = res["viewer"]
    assert n_nodes > 0 and n_profiled == n_nodes and n_pages >= 2
    assert len(res["errs"]) == 6 and all("axyvora-runtime" in e and "axyvora-ml" in e for e in res["errs"])
    url = _releases_url(runtime_wheel)
    for err in res["errs"]:  # the wheels are on the releases page, not on PyPI
        assert "`python -m pip uninstall -y axyvora-runtime`" in err and url in err and "restart" in err, err
        assert "pip install axyvora-ml" not in err and "both installed" not in err, err
    assert "(runtime package)" in proc.stdout and "not in the runtime package" in proc.stdout
    assert "both installed" not in proc.stdout + proc.stderr
    assert not any(m.split(".")[1] in ("nn", "optim", "data", "train") for m in res["loaded"])


def test_both_wheels_in_one_environment(runtime_wheel, tmp_path):
    """pip installs a wheel by extracting it into site-packages, so installing both wheels into one environment
    leaves the full package's files (copied here from src/, which the axyvora-ml wheel is built from) beside
    the runtime's ``_flavor`` module. That works as the full package, with one warning on how to clean up,
    since uninstalling either wheel deletes files the other needs."""
    site_dir = tmp_path / "site"
    shutil.copytree(os.path.join(ROOT, "src", "axyvora"), site_dir / "axyvora",
                    ignore=shutil.ignore_patterns("__pycache__"))
    zipfile.ZipFile(runtime_wheel).extractall(site_dir)  # the runtime second: `pip install` full, then runtime
    code = """
import contextlib, io, json
import axyvora as ax
import axyvora.nn as nn
import axyvora.onnx.importer
x = ax.randn(64, 3)  # the README quick start
model = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 1))
opt = ax.optim.Adam(model.parameters(), lr=1e-3)
loss = ((model(x) - 1.0) ** 2).mean()
loss.backward()
opt.step()
from axyvora.cli import build_parser, main
out = io.StringIO()
with contextlib.redirect_stdout(out):
    main(["info"])
commands = build_parser()._subparsers._group_actions[0].choices
print("RESULT" + json.dumps({"flavor": ax.FLAVOR, "both": ax._BOTH_INSTALLED, "file": ax.__file__,
                             "loss": float(loss.item()), "info": json.loads(out.getvalue()),
                             "init": "init" in commands}))
"""
    proc = _run_isolated(str(site_dir), code)
    assert proc.returncode == 0, proc.stderr[-3000:]
    res = json.loads(proc.stdout.split("RESULT", 1)[1])
    assert res["file"].startswith(str(site_dir)) and res["both"] is True
    assert res["flavor"] == "full" and res["info"]["flavor"] == "full" and res["init"]
    assert np.isfinite(res["loss"])
    warning = [ln for ln in proc.stderr.splitlines() if "UserWarning" in ln]
    assert len(warning) == 1, proc.stderr  # once, at import
    assert f"both installed in {site_dir}." in warning[0], warning[0]
    assert "`python -m pip uninstall -y axyvora-runtime axyvora-ml`" in warning[0], warning[0]
    assert _releases_url(runtime_wheel) in warning[0] and "pip install axyvora-ml" not in warning[0]
