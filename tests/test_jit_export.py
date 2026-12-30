"""JIT tracing, graph export, inference runtime and quantization."""

import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
import axyvora.optim.functional as axo
from axyvora.jit import ConcretizationError, TracingError


def test_jit_matches_eager_and_caches():
    calls = []

    def f(x, y):
        calls.append(1)
        return ax.tanh(x @ y) * 2 + x.sum()

    jf = ax.jit(f)
    x, y = ax.randn(3, 4), ax.randn(4, 2)
    np.testing.assert_allclose(jf(x, y).numpy(), f(x, y).numpy(), rtol=1e-6)
    jf(ax.randn(3, 4), ax.randn(4, 2))
    assert len(calls) == 2  # one trace + one eager reference call
    jf(ax.randn(5, 4), ax.randn(4, 2))
    assert jf.cache_size == 2


def test_jit_reads_parameters_live():
    lin = nn.Linear(3, 2)
    jl = ax.jit(lin)
    x = ax.randn(4, 3)
    with ax.no_grad():
        a = jl(x).numpy()
        lin.weight.mul_(2.0)
        b = jl(x).numpy()
        np.testing.assert_allclose(b, lin(x).numpy(), rtol=1e-6)
    assert not np.allclose(a, b)


def test_jit_falls_back_to_eager_when_grads_needed():
    lin = nn.Linear(3, 1)
    jl = ax.jit(lin)
    with pytest.warns(RuntimeWarning):
        out = jl(ax.randn(2, 3)).sum()
    out.backward()
    assert lin.weight.grad is not None


def test_jit_specializes_data_dependent_control_flow_export_stays_strict():
    def branchy(x):
        return x * 2 if x.sum() > 0 else x

    f = ax.jit(branchy)
    np.testing.assert_allclose(f(ax.ones(3)).numpy(), 2 * np.ones(3))
    np.testing.assert_allclose(f(-ax.ones(3)).numpy(), -np.ones(3))  # guard fails -> second specialisation
    np.testing.assert_allclose(f(ax.ones(3)).numpy(), 2 * np.ones(3))
    assert f.num_specializations == 2 and f.stats["traces"] == 2
    with pytest.raises(ConcretizationError):  # an exported graph has no Python to fall back on
        ax.export(branchy, ax.ones(3))


def test_jit_errors_on_side_effects():

    def mutate(x):
        y = ax.zeros(3)
        y[0] = 1.0
        return x + y

    with pytest.raises(TracingError):
        ax.jit(mutate)(ax.ones(3))

    def stateful(x):
        w = ax.ones(3, requires_grad=True)
        (w * x).sum().backward()
        return w.grad

    with pytest.raises(TracingError):
        ax.jit(stateful)(ax.ones(3))


def test_jit_respects_train_eval_mode():
    m = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))
    jm = ax.jit(m)
    x = ax.ones(64, 4)
    with ax.no_grad():
        m.eval()
        e1 = jm(x).numpy()
        m.train()
        t1 = jm(x).numpy()
        t2 = jm(x).numpy()
    np.testing.assert_allclose(e1, m.eval()(x).numpy(), rtol=1e-6)
    assert not np.allclose(t1, t2)  # dropout re-sampled on every replay


def test_jit_functional_training_step_matches_eager():
    rng = np.random.default_rng(0)
    X = ax.tensor(rng.standard_normal((32, 3)))
    Y = ax.tensor(rng.standard_normal((32, 1)))
    tx = axo.adam(0.05)

    def loss_fn(p, x, y):
        return ((F.linear(x, p["w"], p["b"]) - y) ** 2).mean()

    def step(p, s, x, y):
        loss, g = ax.value_and_grad(loss_fn)(p, x, y)
        u, s = tx.update(g, s, p)
        return axo.apply_updates(p, u), s, loss

    p0 = {"w": ax.zeros(1, 3), "b": ax.zeros(1)}
    s0 = tx.init(p0)
    pe, se = p0, s0
    pj, sj = p0, s0
    jstep = ax.jit(step)
    for _ in range(15):
        pe, se, le = step(pe, se, X, Y)
        pj, sj, lj = jstep(pj, sj, X, Y)
    np.testing.assert_allclose(pj["w"].numpy(), pe["w"].numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lj.numpy(), le.numpy(), rtol=1e-5)
    assert jstep.cache_size == 1


def test_jit_static_argnums_and_pytrees():
    @ax.jit
    def f(d, scale):
        return {"y": d["a"] * scale + d["b"], "n": 3}

    out = f({"a": ax.ones(2), "b": ax.zeros(2)}, 2.0)
    assert out["y"].tolist() == [2.0, 2.0] and out["n"] == 3
    g = ax.jit(lambda x, n: x.reshape(n, -1), static_argnums=1)
    assert g(ax.ones(6), 2).shape == (2, 3)
    assert g(ax.ones(6), 3).shape == (3, 2)


class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(4 * 4 * 4, 3)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(F.relu(self.bn(self.conv(x))))
        return F.softmax(self.fc(self.drop(x.flatten(1))), -1)


def test_export_roundtrip_with_dynamic_batch(tmp_path):
    ax.manual_seed(0)
    model = ConvNet()
    model(ax.randn(8, 1, 8, 8))  # update BN stats
    model.eval()
    path = str(tmp_path / "convnet.axm")
    prog = ax.export(model, ax.randn(2, 1, 8, 8), path, dynamic_batch=True, metadata={"labels": ["a", "b", "c"]})
    assert prog.inputs[0].shape == ("batch", 1, 8, 8)
    assert prog.outputs[0].shape == ("batch", 3)
    assert model.training is False
    sess = ax.load_model(path)
    assert sess.metadata["labels"] == ["a", "b", "c"]
    for n in (1, 5, 13):
        x = ax.randn(n, 1, 8, 8)
        with ax.no_grad():
            ref = model(x).numpy()
        np.testing.assert_allclose(sess.run(x), ref, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="axis 2"):
        sess.run(np.zeros((2, 1, 9, 8), np.float32))
    assert "Conv2d" in sess.graph.op_counts() and "Dropout" not in str(sess.graph.op_counts())


def test_export_transformer_dynamic_batch_and_seq(tmp_path):
    ax.manual_seed(1)

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(20, 16)
            self.pos = nn.PositionalEncoding(16, max_len=64)
            layer = nn.TransformerEncoderLayer(16, 4, 32, dropout=0.1, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, 2)
            self.head = nn.Linear(16, 20)

        def forward(self, ids):
            h = self.enc(self.pos(self.emb(ids)), is_causal=True)
            return self.head(h)

    model = TinyLM().eval()
    ids = ax.randint(0, 20, (2, 7))
    prog = ax.export(model, ids, dynamic_axes={0: {0: "batch", 1: "seq"}})
    assert prog.inputs[0].shape == ("batch", "seq")
    assert prog.outputs[0].shape == ("batch", "seq", 20)
    sess = prog.session()
    for b, t in [(1, 3), (3, 11), (4, 7)]:
        x = ax.randint(0, 20, (b, t))
        with ax.no_grad():
            ref = model(x).numpy()
        np.testing.assert_allclose(sess.run(x), ref, rtol=1e-4, atol=1e-5)
    sess2 = ax.InferenceSession(prog.to_bytes())
    np.testing.assert_allclose(sess2.run(ids), sess.run(ids))


def test_export_rnn_dynamic_batch_only():
    lstm = nn.LSTM(3, 5, batch_first=True)

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = lstm
            self.fc = nn.Linear(5, 1)

        def forward(self, x):
            out, (h, c) = self.lstm(x)
            return self.fc(out[:, -1]), h

    m = Wrap()
    prog = ax.export(m, ax.randn(2, 6, 3), dynamic_batch=True, output_names=["y", "h"])
    y, h = prog.session().run(ax.randn(5, 6, 3))
    assert y.shape == (5, 1) and h.shape == (1, 5, 5)
    with pytest.raises(ax.deploy.ExportError, match="structure"):
        ax.export(m, ax.randn(2, 6, 3), dynamic_axes={0: {1: "time"}})


def test_export_rejects_shape_dependent_constants():
    def f(x):
        return x * float(x.shape[0])

    with pytest.raises(ax.deploy.ExportError, match="constant"):
        ax.export(f, ax.ones(3, 2), dynamic_batch=True)


def test_constant_folding_removes_weight_transforms():
    w = ax.randn(4, 3)

    def f(x):
        return x @ (w.T * 2.0) + ax.ones(4)

    prog = ax.export(f, ax.randn(2, 3), dynamic_batch=True)
    assert list(prog.graph.op_counts()) == ["MatMul", "Add"] or set(prog.graph.op_counts()) == {"MatMul", "Add"}
    x = ax.randn(6, 3)
    np.testing.assert_allclose(prog.session().run(x), f(x).numpy(), rtol=1e-5)


def test_quantize_dynamic_and_export(tmp_path):
    ax.manual_seed(2)
    model = nn.Sequential(nn.Linear(16, 256), nn.ReLU(), nn.Linear(256, 4))
    q = ax.quantization.quantize_dynamic(model)
    assert isinstance(q[0], ax.quantization.QuantizedLinear)
    assert ax.quantization.model_size_bytes(q) < 0.35 * ax.quantization.model_size_bytes(model)
    x = ax.randn(8, 16)
    with ax.no_grad():
        np.testing.assert_allclose(q(x).numpy(), model(x).numpy(), atol=0.05)
    ax.export(model, x, str(tmp_path / "f.axm"))
    p_q = ax.export(q, x, str(tmp_path / "q.axm"))
    import os
    assert os.path.getsize(tmp_path / "q.axm") < 0.4 * os.path.getsize(tmp_path / "f.axm")
    assert "Dequantize" in p_q.graph.op_counts()
    sess = ax.load_model(str(tmp_path / "q.axm"))
    assert "Dequantize" not in sess.graph.op_counts()  # folded at load time
    with ax.no_grad():
        np.testing.assert_allclose(sess.run(x), q(x).numpy(), rtol=1e-5, atol=1e-6)
    lazy = ax.load_model(str(tmp_path / "q.axm"), precompute=False)
    assert "Dequantize" in lazy.graph.op_counts()
    np.testing.assert_allclose(lazy.run(x), sess.run(x), rtol=1e-6)


def test_session_named_inputs_and_multiple_outputs():
    def f(a, b):
        return {"sum": a + b, "prod": a * b}

    prog = ax.export(f, (ax.ones(2, 3), ax.ones(2, 3)), input_names=["a", "b"], dynamic_batch=True)
    sess = prog.session()
    out = sess.run(a=np.ones((4, 3), np.float32), b=np.full((4, 3), 2, np.float32))
    assert out["sum"].shape == (4, 3) and out["prod"][0, 0] == 2.0
    d = sess.run_dict({"a": np.ones((1, 3)), "b": np.ones((1, 3))})
    assert set(d) == set(sess.output_names)


def test_export_keeps_every_output_and_names_wrong_names():
    """Fewer ``output_names`` than outputs used to drop the unnamed ones from ``outputs``, ``run_dict`` and ONNX
    files; a ``dynamic_axes`` axis the input does not have was wrapped onto another axis."""
    def f(x):
        return x * 2, x + 1

    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    prog = ax.export(f, x, output_names=["double"])
    assert [s.name for s in prog.outputs] == ["double", "output_1"]
    out = prog.session().run_dict({"input": x})
    np.testing.assert_array_equal(out["double"], x * 2)
    np.testing.assert_array_equal(out["output_1"], x + 1)
    with pytest.raises(ValueError, match=r"3 names, but the model has 2 output"):
        ax.export(f, x, output_names=["a", "b", "c"])
    with pytest.raises(ValueError, match=r"no input 'tokens'; the inputs are \['image'\]"):
        ax.export(f, x, input_names=["image"], dynamic_axes={"tokens": {1: "seq"}})
    with pytest.raises(ValueError, match="no input 1"):
        ax.export(f, x, dynamic_axes={1: {0: "batch"}})
    with pytest.raises(ValueError, match=r"shape \(2, 3\), no axis 2"):
        ax.export(f, x, dynamic_axes={"input": {2: "seq"}})
    assert ax.export(f, x, dynamic_axes={"input": {-1: "seq"}}).inputs[0].shape == (2, "seq")


def test_jit_cache_is_lru_bounded():
    f = ax.jit(lambda x: x * 2, max_cache_size=3)
    for n in range(1, 7):
        f(ax.ones(n))
    assert f.cache_size == 3


def test_export_keeps_zero_dim_constants_and_inputs_zero_dim():
    # regression: folded 0-d constants and 0-d inputs used to come back with shape (1,)
    prog = ax.export(lambda x, s: (x * s, ax.tensor(2.0) * 3.0, s + 1.0),
                     (np.ones(2, np.float32), np.asarray(4.0, np.float32)))
    sess = ax.InferenceSession(prog)
    y, c, s1 = sess.run(np.ones(2, np.float32), np.asarray(4.0, np.float32))
    assert y.shape == (2,) and c.shape == () and s1.shape == ()
    assert float(c) == 6.0 and float(s1) == 5.0


def test_export_with_source_date_epoch_is_byte_identical(tmp_path, monkeypatch):
    """Reproducible builds: with ``SOURCE_DATE_EPOCH`` the file records that time (in ``graph.json`` and in its
    ZIP entries) instead of the clock, so exporting the same model again gives the same bytes and SHA-256."""
    import hashlib
    import json
    import time
    import zipfile

    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
    x = ax.randn(3, 4)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1765843200")  # 2025-12-16 00:00:00 UTC
    paths = []
    for i, clock in enumerate((1_700_000_000.0, 1_800_000_000.0)):  # two exports, years apart on the clock
        monkeypatch.setattr(time, "time", lambda c=clock: c)
        paths.append(str(tmp_path / f"m{i}.axm"))
        ax.export(model, x, paths[-1], dynamic_batch=True)
    monkeypatch.undo()
    digests = {hashlib.sha256(open(p, "rb").read()).hexdigest() for p in paths}
    assert len(digests) == 1
    with zipfile.ZipFile(paths[0]) as zf:
        assert {i.date_time for i in zf.infolist()} == {(2025, 12, 16, 0, 0, 0)}
        assert {i.create_system for i in zf.infolist()} == {3}  # Unix on every OS, so Windows gives the same bytes
        assert json.loads(zf.read("graph.json"))["created"] == "2025-12-16T00:00:00+00:00"
    with ax.no_grad():
        np.testing.assert_allclose(ax.load_model(paths[0]).run(x), model(x).numpy(), rtol=1e-6)

    # unset: the time of the export, as before
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    path = str(tmp_path / "now.axm")
    before = time.time()
    ax.export(model, x, path)
    with zipfile.ZipFile(path) as zf:
        created = json.loads(zf.read("graph.json"))["created"]
    import datetime as dt
    assert before - 2 <= dt.datetime.fromisoformat(created).timestamp() <= time.time() + 1

    # before 1980 (ZIP's first date) the entries say 1980-01-01; anything but whole seconds is an error
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    ax.export(model, x, path)
    with zipfile.ZipFile(path) as zf:
        assert {i.date_time for i in zf.infolist()} == {(1980, 1, 1, 0, 0, 0)}
        assert json.loads(zf.read("graph.json"))["created"] == "1970-01-01T00:00:00+00:00"
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "5000000000")  # 2128: after ZIP's last date, still a valid time
    ax.export(model, x, path)
    with zipfile.ZipFile(path) as zf:
        assert {i.date_time for i in zf.infolist()} == {(2107, 12, 31, 23, 59, 58)}
        assert json.loads(zf.read("graph.json"))["created"] == "2128-06-11T08:53:20+00:00"
    for bad in ("yesterday", "-5", "1.5", "\u00b2", "99999999999999"):
        monkeypatch.setenv("SOURCE_DATE_EPOCH", bad)
        with pytest.raises(ValueError, match="SOURCE_DATE_EPOCH"):
            ax.export(model, x, path)


def _models_with_ops_of_lazy_facets():
    """``name -> (function, example input, op the saved graph must contain)``."""
    rng = np.random.default_rng(0)
    adj = ax.sparse.coo_tensor(np.array([[0, 1, 2, 2], [1, 2, 0, 1]]), rng.normal(size=4).astype(np.float32), (3, 3))
    lin = nn.Linear(4, 4)
    ragged = lambda x: ax.ragged.RaggedTensor.from_row_lengths(x, [2, 0, 1])  # noqa: E731
    return {
        "sparse": (lambda x: adj @ lin(x), rng.normal(size=(3, 4)).astype(np.float32), "SpMM"),
        "ragged_max": (lambda x: ragged(x).max(axis=1), rng.normal(size=(3, 4)).astype(np.float32),
                       "RaggedRowReduce"),
        "ragged_dense": (lambda x: ragged(x).to_tensor(), rng.normal(size=(3, 4)).astype(np.float32),
                         "RaggedToDense"),
        "layer_norm": (nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4)), rng.normal(size=(3, 4)).astype(np.float32),
                       "FusedLayerNorm"),
        "rms_norm": (nn.Sequential(nn.Linear(4, 4), nn.RMSNorm(4)), rng.normal(size=(3, 4)).astype(np.float32),
                     "FusedRMSNorm"),
        "elementwise": (lambda x: ax.exp(ax.sin(x) * 2.0 + 1.0) - x, rng.normal(size=(3, 4)).astype(np.float32),
                        "FusedElementwise"),
    }


def test_saved_models_load_where_their_facet_was_never_imported(tmp_path):
    """A model with a sparse product (any GNN) saved fine and then failed in the process that serves it:
    ``import axyvora`` loads facets on first use, so ``SpMM`` was not registered there."""
    from axyvora.compiler import optimize_program

    files = []
    for name, (fn, x, op) in _models_with_ops_of_lazy_facets().items():
        prog = ax.export(fn, x)
        if op.startswith("Fused"):
            optimize_program(prog)
        assert op in [n.op for n in prog.graph.nodes], name
        path = str(tmp_path / name)
        prog.save(path + ".axm")
        np.savez(path + ".npz", x=x, y=ax.InferenceSession(prog).run(x))
        files.append(path)
    code = ("import sys, numpy as np, axyvora as ax\n"
            "for p in sys.argv[1:]:\n"
            "    d = np.load(p + '.npz')\n"
            "    np.testing.assert_array_equal(ax.load_model(p + '.axm').run(d['x']), d['y'], err_msg=p)\n"
            "print('all loaded')")
    run = subprocess.run([sys.executable, "-c", code, *files], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and "all loaded" in run.stdout, run.stderr


def test_every_op_of_a_lazy_facet_can_be_found_by_name():
    """A new op in a facet needs a dotted name (its module is then imported) or an entry in FACET_OPS."""
    import importlib

    from axyvora import _facets
    from axyvora._tensor import OP_REGISTRY
    from axyvora.jit.graph import FACET_OPS

    for name in _facets.lazy_names() + ("distributed.tensor_parallel", "compiler.fused_ops"):
        importlib.import_module(f"axyvora.{name}")
    never_saved = {  # their attributes are live Python objects (a process group, a module, a function)
        "TPCopy", "TPReduce", "TPGather", "_SparseLookup", "_OdeAdjoint"}
    lazy = {n.split(".")[0] for n in _facets.lazy_names()}
    missing = [op for op, fn in OP_REGISTRY.items()
               if fn.__module__.startswith("axyvora.") and fn.__module__.split(".")[1] in lazy
               and "." not in op and "::" not in op and op not in FACET_OPS and op not in never_saved]
    assert not missing, f"add them to FACET_OPS in src/axyvora/jit/graph.py: {missing}"
    for op, module in FACET_OPS.items():
        assert OP_REGISTRY[op].__module__ == f"axyvora.{module}", op


def _rename_op(source, dest, op):
    """A copy of the ``.axm`` file ``source`` whose first node is called ``op``."""
    with zipfile.ZipFile(source) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    graph = json.loads(parts["graph.json"])
    graph["graph"]["nodes"][0]["op"] = op
    parts["graph.json"] = json.dumps(graph).encode()
    with zipfile.ZipFile(dest, "w") as z:
        for name, data in parts.items():
            z.writestr(name, data)


def test_a_model_file_cannot_import_modules(tmp_path):
    """An op name such as ``planted.X`` imported ``planted``, so opening a file could run any module's code."""
    (tmp_path / "planted.py").write_text("import sys\nprint('PLANTED CODE RAN')\nsys.exit(3)\n")
    (tmp_path / "my_ops.py").write_text(
        "import axyvora as ax\n\n\nclass Double(ax.autograd.Function):\n    @staticmethod\n"
        "    def forward(ctx, x):\n        return 2 * x\n")
    good = str(tmp_path / "good.axm")
    ax.export(lambda x: x.exp(), np.ones(2, np.float32), path=good)
    for name, op in (("planted", "planted.X"), ("main", "axyvora.__main__.X"), ("mine", "my_ops.Double")):
        _rename_op(good, str(tmp_path / f"{name}.axm"), op)
    code = ("import sys, axyvora as ax\n"
            "if len(sys.argv) > 2: __import__(sys.argv[2])\n"
            "try: print(ax.load_model(sys.argv[1] + '.axm').run([1.0, 2.0]).tolist())\n"
            "except KeyError as e: print('refused', e, 'axyvora.__main__' in sys.modules)\n")

    def load(name, *args, **env):
        path = os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")]))
        run = subprocess.run([sys.executable, "-c", code, name, *args], cwd=tmp_path, capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": path, **env}, timeout=120)
        assert run.returncode == 0, run.stderr
        return run.stdout

    for name in ("planted", "main"):
        out = load(name)
        assert out.startswith("refused") and "PLANTED" not in out and "False" in out
    assert "import my_ops before loading the model" in load("mine")
    # what the user asks for still works: importing the module, or allowing it for command-line tools
    assert load("mine", "my_ops") == load("mine", AXYVORA_OP_MODULES="other, my_ops") == "[2.0, 4.0]\n"
    assert load("planted", AXYVORA_OP_MODULES="plant, my_ops").startswith("refused")
