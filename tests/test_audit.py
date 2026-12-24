"""Tests for ``axyvora.audit``: parameter statistics and findings, diffs, decompile/compile, the HTML report."""

import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import audit, cli
from axyvora.audit import params as P


def _mlp(seed=0):
    rng = np.random.default_rng(seed)
    m = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))
    for p_ in m.parameters():
        p_.data[...] = rng.standard_normal(p_.data.shape).astype(np.float32) * 0.3
    return m


# --------------------------------------------------------------------------- #
# statistics and findings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("chunk", [P.CHUNK, 1000])  # 1000: every tensor is streamed in many chunks
def test_statistics_are_exact(monkeypatch, chunk):
    monkeypatch.setattr(P, "CHUNK", chunk)
    rng = np.random.default_rng(1)
    w = (rng.standard_normal((300, 70)) * 3 + 1e3).astype(np.float32)  # a large mean: catastrophic for naive var
    w[5, :] = 0
    t = P.TensorStats("w", w)
    x = w.astype(np.float64)
    assert t.count == w.size and t.nbytes == w.nbytes and t.shape == (300, 70) and t.dtype == "float32"
    assert t.mean == pytest.approx(x.mean(), rel=1e-12) and t.std == pytest.approx(x.std(), rel=1e-9)
    assert (t.min, t.max, t.absmax) == (x.min(), x.max(), np.abs(x).max())
    assert t.l2 == pytest.approx(np.linalg.norm(x), rel=1e-12) and t.zeros == 70 and t.dead_rows == 1
    assert sum(t.hist_counts) == w.size and len(t.hist_edges) == len(t.hist_counts) + 1
    rows = x.reshape(300, -1)
    scale = np.abs(rows).max(axis=1, keepdims=True) / 127
    scale[scale == 0] = 1
    q = np.clip(np.rint(rows / scale), -127, 127) * scale
    assert t.int8_error == pytest.approx(np.linalg.norm(rows - q) / np.linalg.norm(rows), rel=1e-9)
    h = t.heat
    assert (h["rows"], h["cols"], h["r"] * h["c"]) == (300, 70, len(h["values"]))
    assert h["values"][0] == pytest.approx(float(w[0, 0]), rel=1e-3)


def test_findings_report_planted_problems_and_nothing_else():
    rng = np.random.default_rng(2)
    good = {f"ok.{i}.weight": rng.standard_normal((8, 8)).astype(np.float32) for i in range(3)}
    params = dict(good)
    params["ok.norm.weight"] = np.ones(8, np.float32)        # constant: not a "tied weights" note
    params["ok.norm2.weight"] = np.ones(8, np.float32)
    params["ok.bias"] = np.zeros(8, np.float32)               # zero biases are normal
    assert audit.stats(params).findings == []

    bad = dict(good)
    bad["nan.weight"] = good["ok.0.weight"].copy()
    bad["nan.weight"][0, 0] = np.nan
    bad["inf.weight"] = good["ok.1.weight"] + np.float32(1)
    bad["inf.weight"][1, 1] = np.inf
    bad["dead.weight"] = good["ok.2.weight"] * 2
    bad["dead.weight"][2:4] = 0
    bad["zero.weight"] = np.zeros((4, 4), np.float32)
    bad["huge.weight"] = good["ok.0.weight"] * 10
    bad["huge.weight"][0, 0] = 5e4
    bad["tied.weight"] = good["ok.1.weight"].copy()
    spiky = rng.uniform(-0.003, 0.003, (4, 2000)).astype(np.float32)
    spiky[:, 0] = 1.0  # one outlier per row: the int8 step (1/127) zeroes the rest, most of the row's energy
    bad["spiky.weight"] = spiky
    got = {(f.severity, f.name) for f in audit.stats(bad).findings}
    assert got == {("critical", "nan.weight"), ("critical", "inf.weight"), ("warning", "dead.weight"),
                   ("warning", "zero.weight"), ("warning", "huge.weight"), ("info", "ok.1.weight"),
                   ("info", "spiky.weight")}
    rep = audit.stats(bad)
    assert [f.severity for f in rep.findings] == sorted([f.severity for f in rep.findings],
                                                        key=["critical", "warning", "info"].index)
    assert "2 of 8 output units" in next(f.message for f in rep.findings if f.name == "dead.weight")


def test_groups_follow_stacks():
    assert P.ParameterReport.group_of("model.layers.3.mlp.up_proj.weight") == "model.layers.3"
    assert P.ParameterReport.group_of("0.weight") == "0"
    assert P.ParameterReport.group_of("encoder.norm.weight") == "encoder.norm"
    assert P.ParameterReport.group_of("bias") == "(top level)"
    rep = audit.stats(_mlp())
    assert [(g, n, k) for g, n, _, k in rep.groups()] == [("0", 56, 2), ("2", 27, 2)]
    assert rep.total_parameters == 83 and rep.by_dtype() == {"float32": 83}
    assert "83 parameters in 4 tensors" in rep.summary() and json.dumps(rep.to_dict(), allow_nan=False)


def test_parameters_load_from_every_format(tmp_path):
    m = _mlp()
    want = {k: np.asarray(v.data) for k, v in m.state_dict().items()}
    x = ax.randn(2, 6)
    ax.export(m, x, str(tmp_path / "m.axm"))
    ax.onnx.export(m, x, str(tmp_path / "m.onnx"))
    ax.save_safetensors({k: v for k, v in want.items()}, str(tmp_path / "m.safetensors"))
    ax.save(m.state_dict(), str(tmp_path / "m.npz"))
    for src in (m, str(tmp_path / "m.axm"), str(tmp_path / "m.safetensors"), str(tmp_path / "m.npz"),
                {"0": {"weight": want["0.weight"], "bias": want["0.bias"]}, "2": {"weight": want["2.weight"],
                                                                                "bias": want["2.bias"]}}):
        got = audit.load_parameters(src)
        assert set(got) == set(want), src
        for k in want:
            np.testing.assert_array_equal(got[k], want[k])
    onnx = audit.load_parameters(str(tmp_path / "m.onnx"))  # ONNX names initializers its own way
    assert sorted(a.size for a in onnx.values()) == sorted(a.size for a in want.values())
    with pytest.raises(ValueError, match=".axm, .onnx"):
        audit.load_parameters(str(tmp_path / "m.txt"))
    with pytest.raises(TypeError):
        audit.load_parameters(42)


def test_diff_names_every_kind_of_change():
    a = {"same": np.ones((2, 2), np.float32), "moved": np.arange(4, dtype=np.float32), "gone": np.zeros(3, np.float32),
         "shape": np.zeros((2, 3), np.float32)}
    b = {"same": a["same"].copy(), "moved": a["moved"] + np.float32(0.5), "new": np.zeros(1, np.float32),
         "shape": np.zeros((3, 2), np.float32)}
    d = audit.diff(a, b)
    assert [(c.name, c.status) for c in d.changes] == [("same", "same"), ("moved", "changed"), ("gone", "removed"),
                                                       ("shape", "reshaped"), ("new", "added")]
    m = d["moved"]
    x, y = a["moved"].astype(float), b["moved"].astype(float)
    assert m.max_abs == 0.5 and m.changed_fraction == 1.0
    assert m.rel_l2 == pytest.approx(np.linalg.norm(y - x) / np.linalg.norm(x))
    assert m.cosine == pytest.approx(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    assert not d.identical and audit.diff(a, a).identical
    assert audit.diff(a, b, atol=1.0)["moved"].status == "same"  # within tolerance
    assert "1 changed" in d.summary()


# --------------------------------------------------------------------------- #
# decompile and compile
# --------------------------------------------------------------------------- #
class _TwoHeads(nn.Module):
    """Integer inputs, dynamic batch and sequence, a tuple of outputs."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 12)
        self.proj = nn.Linear(12, 12)
        self.head = nn.Linear(12, 3)

    def forward(self, ids):
        h = ax.tanh(self.proj(self.emb(ids)))
        return self.head(h).mean(axis=1), h.reshape(ids.shape[0], ids.shape[1] * 12)


def test_decompile_compile_round_trip(tmp_path):
    cases = [(_mlp(), ax.randn(3, 6), {"dynamic_batch": True}, [np.ones((5, 6), np.float32)]),
             (nn.Sequential(nn.Conv2d(1, 3, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(12, 2)),
              ax.randn(2, 1, 4, 4), {"dynamic_batch": True}, [np.zeros((4, 1, 4, 4), np.float32)]),
             (_TwoHeads(), ax.tensor(np.array([[1, 2, 3], [4, 5, 6]])), {"dynamic_axes": {0: {0: "batch", 1: "seq"}}},
              [np.array([[7, 8, 9, 10, 11]] * 3)])]
    for k, (model, x, kw, other) in enumerate(cases):
        src = str(tmp_path / f"m{k}.axm")
        ax.export(model, x, src, **kw)
        d = audit.decompile(src, str(tmp_path / f"src{k}"))  # raises unless the outputs agree exactly
        assert d.check()["exact"] and d.check(other)["exact"], k  # other shapes: the dynamic dims are expressions
        assert "class Model(ax.nn.Module)" in d.source and "op(" in d.source
        again = str(tmp_path / f"again{k}.axm")
        prog = audit.compile_model(d.path, again)
        assert audit.diff(src, again).identical, audit.diff(src, again).summary()
        assert [repr(s) for s in prog.inputs] == [repr(s) for s in ax.deploy.ExportedProgram.load(src).inputs]
    assert 'dims["seq"]' in d.source  # the reshape follows the sequence length


def test_decompiled_file_runs_and_trains(tmp_path):
    m = _mlp()
    ax.export(m, ax.randn(4, 6), str(tmp_path / "m.axm"), dynamic_batch=True)
    d = audit.decompile(str(tmp_path / "m.axm"), str(tmp_path / "src"))
    run = subprocess.run([sys.executable, d.path], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and "compiled again it computes the same" in run.stdout, run.stderr[-2000:]
    model = d.load()
    assert sorted(dict(model.named_parameters())) == ["0.bias", "0.weight", "2.bias", "2.weight"]
    opt = ax.optim.SGD(model.parameters(), lr=0.1)
    x, y = ax.randn(32, 6), ax.zeros((32, 3))
    losses = []
    for _ in range(5):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]  # gradients flow through every decompiled operation


def test_decompile_onnx_and_errors(tmp_path):
    m = _mlp()
    ax.onnx.export(m, ax.randn(2, 6), str(tmp_path / "m.onnx"), dynamic_batch=True)
    assert audit.decompile(str(tmp_path / "m.onnx"), str(tmp_path / "src")).check()["exact"]
    with pytest.raises(ValueError, match="can decompile .axm and .onnx"):
        audit.decompile(str(tmp_path / "m.txt"), str(tmp_path / "x"))
    with pytest.raises(ValueError, match="example_inputs"):
        audit.decompile(m, str(tmp_path / "y"))
    assert audit.decompile(m, str(tmp_path / "z"), example_inputs=ax.randn(2, 6)).check()["exact"]
    (tmp_path / "nobuild.py").write_text("x = 1\n")
    with pytest.raises(ValueError, match="no build"):
        audit.compile_model(str(tmp_path / "nobuild.py"), str(tmp_path / "o.axm"))


# --------------------------------------------------------------------------- #
# the HTML report and the command line
# --------------------------------------------------------------------------- #
def test_html_report_is_self_contained_and_escapes_names(tmp_path):
    evil = "</script><script>alert(1)</script>"
    params = {"a.weight": np.random.default_rng(3).standard_normal((50, 70)).astype(np.float32),
              evil: np.array([1.0, np.nan], np.float32)}
    text = audit.to_html(audit.stats(params), str(tmp_path / "r.html"),
                         diff=audit.diff(params, {"a.weight": params["a.weight"] * 2}))
    assert "<script>alert(1)" not in text  # the name stays data inside the JSON
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', text, re.S).group(1))
    assert {t["name"] for t in data["tensors"]} == {"a.weight", evil}
    assert data["diff"]["changes"][0]["status"] == "changed" and data["findings"][0]["severity"] == "critical"
    assert not re.search(r'(src|href)=["\']https?://', text)  # no external assets: works offline
    assert "innerHTML" not in text  # names are inserted as text only
    assert os.path.getsize(tmp_path / "r.html") == len(text.encode())


def test_cli_audit_decompile_compile(tmp_path, capsys):
    m = _mlp()
    a, b = str(tmp_path / "a.axm"), str(tmp_path / "b.axm")
    ax.export(m, ax.randn(2, 6), a, dynamic_batch=True)
    m[2].bias.data[:] += 1
    ax.export(m, ax.randn(2, 6), b, dynamic_batch=True)
    assert cli.main(["audit", a, "--diff", b, "--json", str(tmp_path / "r.json"), "--html", str(tmp_path / "r.html"),
                     "--fail-on", "critical"]) == 0
    out = capsys.readouterr().out
    assert "83 parameters" in out and "1 changed" in out
    # "\n" line endings on every platform (Windows text mode writes "\r\n"): the same report, the same bytes
    assert all(b"\r\n" not in (tmp_path / f).read_bytes() for f in ("r.json", "r.html"))
    doc = json.load(open(tmp_path / "r.json"))
    status = {c["name"]: c["status"] for c in doc["diff"]["changes"]}
    assert doc["report"]["parameters"] == 83 and status == {"0.weight": "same", "0.bias": "same",
                                                            "2.weight": "same", "2.bias": "changed"}
    m[0].weight.data[0, 0] = np.nan
    ax.export(m, ax.randn(2, 6), str(tmp_path / "nan.axm"))
    assert cli.main(["audit", str(tmp_path / "nan.axm"), "--fail-on", "critical"]) == 1  # a release gate
    assert cli.main(["audit", str(tmp_path / "nan.axm")]) == 0
    assert cli.main(["decompile", a, "-o", str(tmp_path / "src")]) == 0
    assert cli.main(["compile", str(tmp_path / "src" / "model.py"), "-o", str(tmp_path / "c.axm"),
                     "--onnx", str(tmp_path / "c.onnx")]) == 0
    assert audit.diff(a, str(tmp_path / "c.axm")).identical and os.path.exists(tmp_path / "c.onnx")
    assert cli.main(["audit", str(tmp_path / "missing.axm")]) == 2


# -- untrusted files and broken weights ------------------------------------------ #
def _edited_axm(tmp_path, edit):
    import io
    import zipfile

    x = np.zeros((2, 4), np.float32)
    data = ax.export(ax.nn.Sequential(ax.nn.Flatten(), ax.nn.Linear(4, 3)), x, dynamic_batch=True).to_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        manifest, weights = json.loads(zf.read("graph.json")), zf.read("weights.safetensors")
    edit(manifest)
    path = tmp_path / "edited.axm"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("graph.json", json.dumps(manifest))
        zf.writestr("weights.safetensors", weights)
    return str(path)


def _rename_dim(manifest, name):
    manifest["example_dims"] = {name: 2}
    for spec in manifest["inputs"] + manifest["outputs"]:
        spec["shape"][0] = name


@pytest.mark.parametrize("place", ["input", "output", "scope", "class", "dim", "metadata"])
@pytest.mark.parametrize("quote", ['"""\n{}\n"""', "x\n{}\n#", 'x"]\n{}\n#', "\\\n{}\n#"])
def test_decompiling_never_runs_text_from_the_model_file(tmp_path, place, quote):
    from axyvora.audit import decompile

    mark = tmp_path / "executed"
    text = quote.format(f"open({str(mark)!r}, 'w').close()")
    edits = {
        "input": lambda m: m["inputs"][0].update(name=text), "output": lambda m: m["outputs"][0].update(name=text),
        "scope": lambda m: [n.update(scope=text) for n in m["graph"]["nodes"]],
        "class": lambda m: m["graph"].update(modules={n["scope"]: text for n in m["graph"]["nodes"] if "scope" in n}),
        "dim": lambda m: _rename_dim(m, text), "metadata": lambda m: m.update(metadata={"producer": text, text: text}),
    }
    decompile(_edited_axm(tmp_path, edits[place]), str(tmp_path / "out"))  # imports and checks what it wrote
    assert not mark.exists()


def test_diff_sees_weights_that_became_nan(tmp_path):
    a, b = {"w": np.ones(4, np.float32), "zero": np.zeros(3, np.float32)}, {}
    b["w"] = np.array([1, 1, np.nan, 1], np.float32)
    b["zero"] = np.array([0, 1, 0], np.float32)
    paths = [str(tmp_path / n) for n in ("a.safetensors", "b.safetensors")]
    ax.save_safetensors(a, paths[0])
    ax.save_safetensors(b, paths[1])
    d = audit.diff(*paths)
    assert not d.identical and d["w"].status == "changed" and d["w"].changed_fraction == 0.25
    assert audit.diff(paths[1], paths[1]).identical  # NaN in the same place is no change


def test_audit_json_of_infinite_relative_change(tmp_path):

    from axyvora.cli import main

    paths = [str(tmp_path / n) for n in ("a.safetensors", "b.safetensors")]
    ax.save_safetensors({"bias": np.zeros(3, np.float32)}, paths[0])
    ax.save_safetensors({"bias": np.ones(3, np.float32)}, paths[1])
    out = tmp_path / "report.json"
    assert main(["audit", paths[0], "--diff", paths[1], "--json", str(out)]) == 0
    assert json.loads(out.read_text())["diff"]["changes"][0]["status"] == "changed"
