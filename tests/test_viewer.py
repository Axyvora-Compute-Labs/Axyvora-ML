"""Model graph viewer (``axyvora.viewer`` / ``axyvora view``), module scopes and ONNX value_info."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import urllib.error
import urllib.request

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora.cli import main as cli_main
from axyvora.deploy import ExportedProgram
from axyvora.viewer import ViewerServer, build_view, load_graph, op_category, save_html, to_html
from axyvora.viewer.layout import _crossings, _pav, layout

try:
    import onnx
except ImportError:  # pragma: no cover
    onnx = None
try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


def _cnn():
    ax.manual_seed(0)
    return nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(4 * 4 * 4, 8), nn.GELU(), nn.Linear(8, 3)).eval()


X = np.random.default_rng(0).standard_normal((2, 1, 8, 8)).astype(np.float32)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("viewer")
    prog = ax.export(_cnn(), X[:1], dynamic_batch=True, metadata={"labels": ["a", "b", "c"]})
    axm = str(d / "cnn.axm")
    prog.save(axm)
    onnx_path = str(d / "cnn.onnx")
    ax.onnx.export(prog, path=onnx_path)
    return {"dir": d, "axm": axm, "onnx": onnx_path, "prog": prog}


# --------------------------------------------------------------------------- #
# module scopes recorded at export
# --------------------------------------------------------------------------- #
class TestScopes:
    def test_nodes_carry_module_paths(self, files):
        prog = files["prog"]
        scopes = [n.scope for n in prog.graph.nodes]
        assert all(scopes), scopes
        assert prog.modules["0"] == "Conv2d" and prog.modules["1"] == "BatchNorm2d"
        assert {prog.modules[s] for s in scopes} >= {"Conv2d", "BatchNorm2d", "ReLU", "Linear", "GELU"}

    def test_scopes_survive_save_and_load(self, files):
        loaded = ExportedProgram.load(files["axm"])
        assert [n.scope for n in loaded.graph.nodes] == [n.scope for n in files["prog"].graph.nodes]
        assert loaded.modules == files["prog"].modules

    def test_nested_modules_use_the_innermost_path(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 4)

            def forward(self, x):
                return self.fc(x).relu() + x  # relu and add belong to the block itself

        net = nn.Sequential(Block(), nn.Linear(4, 2))
        prog = ax.export(net, np.ones((1, 4), np.float32))
        scopes = [(n.op, n.scope) for n in prog.graph.nodes]
        assert ("Linear", "0.fc") in scopes and ("Relu", "0") in scopes and ("Linear", "1") in scopes
        assert prog.modules == {"0": "Block", "0.fc": "Linear", "1": "Linear"}
        # the hooks are removed afterwards and the thread's scope stack is empty
        from axyvora.jit.tracer import scope_stack

        assert scope_stack() == [] and not net[0]._forward_hooks and not net[0].fc._forward_pre_hooks

    def test_functions_and_old_files_have_no_scopes(self, tmp_path):
        prog = ax.export(lambda a: a * 2 + 1, np.ones((2, 3), np.float32))
        assert all(n.scope == "" for n in prog.graph.nodes) and prog.modules == {}
        manifest = prog.manifest()
        assert "modules" not in manifest["graph"] and all("scope" not in n for n in manifest["graph"]["nodes"])


# --------------------------------------------------------------------------- #
# ONNX: value_info and scoped node names (shown by Netron and the viewer)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(onnx is None or ort is None, reason="needs `onnx` and `onnxruntime`")
class TestOnnxValueInfo:
    def test_intermediate_shapes_are_recorded_and_valid(self, files):
        m = onnx.load(files["onnx"])
        onnx.checker.check_model(m, full_check=True)  # value_info must agree with ONNX shape inference
        shapes = {vi.name: [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]
                  for vi in m.graph.value_info}
        assert len(shapes) >= 8
        assert ["batch", 4, 8, 8] in shapes.values() and ["batch", 8] in shapes.values()
        assert all(n.name.startswith(("/", "output_")) for n in m.graph.node)
        assert any(n.name.startswith("/1/") for n in m.graph.node)  # BatchNorm2d is module "1"
        sess = ort.InferenceSession(files["onnx"], providers=["CPUExecutionProvider"])
        np.testing.assert_allclose(sess.run(None, {"input": X})[0], _cnn()(ax.tensor(X)).numpy(), atol=1e-5)

    def test_data_dependent_shapes_are_not_guessed(self):
        def f(x):
            return x[x > 0.5] * 2  # output length depends on the values

        data = ax.onnx.export(f, np.array([0.1, 0.9, 0.7], np.float32))
        m = onnx.load_from_string(data)
        onnx.checker.check_model(m, full_check=True)
        for vi in m.graph.value_info:
            assert vi.type.tensor_type.shape.dim[0].dim_value != 0

    def test_value_info_can_be_disabled(self, files):
        m = onnx.load_from_string(ax.onnx.export(files["prog"], value_info=False))
        assert len(m.graph.value_info) == 0


def test_shape_probing_does_not_advance_the_global_rng():
    prog = ax.export(lambda x: nn.functional.dropout(x, 0.5, training=True), np.ones((2, 3), np.float32),
                     dynamic_batch=True)
    assert any(n.op.startswith("Random") for n in prog.graph.nodes)
    ax.manual_seed(1)
    before = ax.random.get_rng_state()
    shapes = prog.value_shapes()
    assert shapes is not None and ax.random.get_rng_state() == before
    assert shapes[prog.graph.outputs[0]][1] == ("batch", 3)


def test_written_files_respect_the_umask(files):
    mode = stat.S_IMODE(os.stat(files["axm"]).st_mode)
    expected = 0o666 & ~_umask()
    assert mode == expected == stat.S_IMODE(os.stat(files["onnx"]).st_mode)


def _umask() -> int:
    m = os.umask(0)
    os.umask(m)
    return m


# --------------------------------------------------------------------------- #
# graph extraction
# --------------------------------------------------------------------------- #
class TestLoadGraph:
    def test_axm(self, files):
        g = load_graph(files["axm"])
        assert g.format == "axm" and g.name == "cnn.axm"
        assert [g.tensors[n]["display"] for n in g.inputs] == ["input"]
        assert g.tensors[g.inputs[0]]["shape"] == ["batch", 1, 8, 8]
        ops = [n["op"] for n in g.nodes]
        assert ops[0] == "Conv2d" and ops.count("Linear") == 2
        conv = g.nodes[0]
        assert conv["module"] == "Conv2d" and conv["attrs"]["padding"] == "[1, 1, 1, 1]"
        w = g.tensors[conv["inputs"][1]["tensor"]]
        assert w["kind"] == "initializer" and w["shape"] == [4, 1, 3, 3]
        st = w["stats"]
        ref = files["prog"].weights["0.weight"]
        assert st["size"] == 36 and abs(st["mean"] - float(ref.mean())) < 1e-6 and sum(st["hist"]["counts"]) == 36
        # every intermediate value has an inferred shape with the symbolic batch dimension
        for n in g.nodes:
            for o in n["outputs"]:
                assert g.tensors[o["tensor"]]["shape"][0] == "batch"
        assert g.metadata == {"labels": ["a", "b", "c"]}
        assert g.num_parameters() > 0 and "weight values" in g.summary()

    def test_producers_and_consumers_are_linked(self, files):
        g = load_graph(files["axm"])
        for k, n in enumerate(g.nodes):
            for o in n["outputs"]:
                assert g.tensors[o["tensor"]]["producer"] == k
            for i in n["inputs"]:
                assert k in g.tensors[i["tensor"]]["consumers"]

    def test_onnx_matches_netron_style_names(self, files):
        g = load_graph(files["onnx"])
        assert g.format == "onnx" and g.properties["opset"].startswith("ai.onnx v")
        conv = next(n for n in g.nodes if n["op"] == "Conv")
        assert [i["label"] for i in conv["inputs"]][:2] == ["X", "W"]
        assert conv["scope"] == "0" and conv["attrs"]["pads"] == "[1, 1, 1, 1]"
        assert g.tensors[g.outputs[0]]["shape"] == ["batch", 3]
        assert g.metadata == {"labels": ["a", "b", "c"]}

    def test_onnx_from_bytes_and_shape_inference_for_files_without_value_info(self, files):
        data = ax.onnx.export(files["prog"], value_info=False)
        g = load_graph(data, name="x.onnx")
        missing = [t for t in g.tensors.values() if t["kind"] == "value" and t["shape"] is None]
        if onnx is None:  # pragma: no cover
            assert missing and any("install `onnx`" in n for n in g.notes)
        else:
            assert not missing and any("onnx.shape_inference" in n for n in g.notes)

    def test_module_and_function(self):
        g = load_graph(_cnn(), X[:1], dynamic_batch=True)
        assert g.name == "Sequential" and len(g.nodes) > 5
        g2 = load_graph(lambda a, b: (a @ b).relu(), (np.ones((2, 3), np.float32), np.ones((3, 4), np.float32)))
        assert [n["op"] for n in g2.nodes] == ["MatMul", "Relu"]
        with pytest.raises(ValueError, match="example_inputs"):
            load_graph(_cnn())

    def test_optimize_and_profile(self, files):
        g = load_graph(files["axm"], optimize=True, profile=3)
        raw = load_graph(files["axm"])
        assert len(g.nodes) < len(raw.nodes)
        assert g.properties["optimizations"]["nodes_after"] == len(g.nodes)
        assert all(n["profile_ms"] >= 0 for n in g.nodes) and "per run" in g.properties["profile"]
        with pytest.raises(ValueError, match="need an .axm"):
            load_graph(files["onnx"], profile=True)

    def test_dims_override_probe_sizes(self, files):
        g = load_graph(files["axm"], profile=1, dims={"batch": 5})
        assert "batch=5" in g.properties["profile"]

    def test_bad_input(self, tmp_path):
        p = tmp_path / "junk.onnx"
        p.write_bytes(b"\x07\x07 not a model")
        with pytest.raises(ValueError, match="could not read"):
            load_graph(str(p))

    @pytest.mark.parametrize("op,cat", [("Conv2d", "layer"), ("MatMulInteger", "layer"), ("Floor", "math"),
                                        ("DequantizeLinear", "quantize"), ("Softmax", "activation"),
                                        ("LayerNormalization", "normalization"), ("MaxPool", "pool"),
                                        ("Reshape", "shape"), ("ReduceMean", "reduce"), ("Where", "logic"),
                                        ("If", "control"), ("Constant", "data"), ("FusedElementwise", "fused"),
                                        ("Maximum", "math"), ("Or", "logic")])
    def test_categories(self, op, cat):
        assert op_category(op) == cat


# --------------------------------------------------------------------------- #
# layout
# --------------------------------------------------------------------------- #
class TestLayout:
    def test_pav_respects_separation_and_fits_targets(self):
        x = _pav([0.0, 0.0, 10.0], [1.0, 1.0, 1.0], [0.0, 5.0, 10.0])
        assert x[1] - x[0] >= 5 - 1e-9 and x[2] - x[1] >= 5 - 1e-9
        assert _pav([0.0, 20.0], [1.0, 1.0], [0.0, 5.0]) == [0.0, 20.0]  # no conflict: targets kept

    def test_crossings(self):
        assert _crossings({0: 0, 1: 1}, {2: 0, 3: 1}, [(0, 2), (1, 3)]) == 0
        assert _crossings({0: 0, 1: 1}, {2: 0, 3: 1}, [(0, 3), (1, 2)]) == 1

    def test_layers_flow_downwards_without_overlap(self):
        rng = np.random.default_rng(0)
        n = 60
        sizes = [(float(rng.integers(40, 160)), float(rng.integers(20, 60))) for _ in range(n)]
        edges = sorted({(int(a), int(b)) for a, b in rng.integers(0, n, size=(120, 2)) if a < b})
        res = layout(sizes, edges)
        pos = res["nodes"]
        for u, v in edges:
            assert pos[u][1] < pos[v][1]
        for i in range(n):  # boxes never overlap
            for j in range(i + 1, n):
                (xi, yi), (xj, yj) = pos[i], pos[j]
                overlap_x = abs(xi - xj) < (sizes[i][0] + sizes[j][0]) / 2
                overlap_y = abs(yi - yj) < (sizes[i][1] + sizes[j][1]) / 2
                assert not (overlap_x and overlap_y), (i, j)
        for (u, v), pts in zip(edges, res["edges"]):
            assert pts[0] == (pos[u][0], pos[u][1] + sizes[u][1] / 2)
            assert pts[-1][1] == pos[v][1] - sizes[v][1] / 2
        assert all(0 <= x <= res["width"] for x, _ in pos)

    def test_chain_and_diamond_have_no_crossings(self):
        assert layout([(50, 20)] * 4, [(0, 1), (1, 2), (2, 3)])["crossings"] == 0
        assert layout([(50, 20)] * 4, [(0, 1), (0, 2), (1, 3), (2, 3)])["crossings"] == 0

    def test_cycles_and_empty_graphs_do_not_fail(self):
        assert layout([], [])["nodes"] == []
        res = layout([(40, 20)] * 3, [(0, 1), (1, 2), (2, 0)])
        assert len(res["edges"]) == 3 and all(len(p) >= 2 for p in res["edges"])


# --------------------------------------------------------------------------- #
# views and HTML
# --------------------------------------------------------------------------- #
class TestView:
    def test_flat_view(self, files):
        g = load_graph(files["axm"])
        v = build_view(g)
        kinds = [n["kind"] for n in v["nodes"]]
        assert kinds.count("input") == 1 and kinds.count("output") == 1 and kinds.count("op") == len(g.nodes)
        conv = next(n for n in v["nodes"] if n.get("label") == "Conv2d")
        assert conv["rows"][0]["k"] == "weight" and conv["rows"][0]["v"] == "⟨4×1×3×3⟩"
        assert all(e["label"].startswith("⟨batch") for e in v["edges"])

    def test_module_view_groups_each_module_call(self, files):
        g = load_graph(files["axm"])
        v = build_view(g, modules=True)
        groups = [n for n in v["nodes"] if n["kind"] == "group"]
        assert [n["label"] for n in groups] == ["Conv2d", "BatchNorm2d", "ReLU", "MaxPool2d", "Flatten", "Linear",
                                                 "GELU", "Linear"]
        bn = groups[1]
        assert bn["cat"] == "normalization" and len(bn["members"]) > 1
        assert sorted(k for n in groups for k in n["members"]) == list(range(len(g.nodes)))
        assert all(e["s"] != e["t"] for e in v["edges"]) and len(v["edges"]) == len(groups) + 1

    def test_onnx_module_view_from_node_names(self, files):
        g = load_graph(files["onnx"])
        v = build_view(g, modules=True)
        assert [n["scope"] for n in v["nodes"] if n["kind"] == "group"][:2] == ["0", "1"]

    def test_html_is_self_contained_and_escapes_data(self, tmp_path):
        evil = "</script><script>alert(1)</script><!--"
        prog = ax.export(lambda a: a + 1, np.ones((1, 2), np.float32), metadata={"note": evil})
        html = to_html(load_graph(prog, name="<b>x</b>"))
        # data can neither close the <script> element nor open an HTML comment inside it
        assert html.count("</script") == 2 and html.count("<!--") == 0
        assert "<title>&lt;b&gt;x&lt;/b&gt;" in html
        assert "http://" not in html.replace("http://www.w3.org/2000/svg", "")  # no external resources
        data = html.split('id="axv-data">', 1)[1].split("</script>", 1)[0]
        assert json.loads(data.replace("<\\/", "</").replace("<\\!--", "<!--"))["model"]["metadata"]["note"] == evil
        path = save_html(prog, str(tmp_path / "sub" / "x.html"))
        assert os.path.getsize(path) > 10_000

    def test_non_finite_weights_are_json_safe(self):
        prog = ax.export(lambda a: a * ax.tensor(np.array([np.inf, np.nan, 1.0], np.float32)),
                         np.ones(3, np.float32), optimize=False)
        g = load_graph(prog)
        w = next(t for t in g.tensors.values() if t["kind"] == "initializer")
        assert w["stats"]["non_finite"] == 2 and w["stats"]["min"] == 1.0
        to_html(g)  # allow_nan=False would raise on NaN


# --------------------------------------------------------------------------- #
# server and CLI
# --------------------------------------------------------------------------- #
class TestServerAndCli:
    def test_server_serves_and_opens_files(self, files):
        with ViewerServer(load_graph(files["axm"]), port=0) as srv:
            html = urllib.request.urlopen(srv.url, timeout=10).read().decode()
            assert "const SERVER = true" in html and "cnn.axm" in html
            data = open(files["onnx"], "rb").read()
            req = urllib.request.Request(srv.url + "api/open?name=../../cnn.onnx", data=data, method="POST")
            res = json.loads(urllib.request.urlopen(req, timeout=30).read())
            assert res["model"]["name"] == "cnn.onnx" and res["model"]["format"] == "onnx"
            cur = json.loads(urllib.request.urlopen(srv.url + "api/model", timeout=10).read())
            assert cur["model"]["name"] == "cnn.onnx"
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(urllib.request.Request(srv.url + "api/open?name=a", data=b"\x07junk",
                                                              method="POST"), timeout=10)
            assert e.value.code == 400 and "could not read" in json.loads(e.value.read())["error"]
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(srv.url + "secret", timeout=10)
            assert e.value.code == 404

    def test_cli_writes_html(self, files, tmp_path, capsys):
        out = str(tmp_path / "v.html")
        assert cli_main(["view", files["onnx"], "-o", out]) == 0
        assert "wrote" in capsys.readouterr().out and os.path.getsize(out) > 10_000
        assert cli_main(["view", files["axm"], "-o", out, "--optimize", "--profile", "2", "--dim", "batch=3"]) == 0
        assert cli_main(["view", str(tmp_path / "missing.axm"), "-o", out]) == 2
        assert cli_main(["view", files["onnx"], "--profile", "-o", out]) == 2


# --------------------------------------------------------------------------- #
# the page itself, in a real browser (when one is installed)
# --------------------------------------------------------------------------- #
def _chrome():
    windows = [os.path.join(os.environ[v], "Google", "Chrome", "Application", "chrome.exe")
               for v in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA") if os.environ.get(v)]
    for c in (os.environ.get("AXYVORA_TEST_BROWSER"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser"), *windows):
        if c and os.path.exists(c):
            return c
    return None


@pytest.mark.skipif(_chrome() is None, reason="no Chrome/Chromium found (set AXYVORA_TEST_BROWSER)")
@pytest.mark.parametrize("which", ["axm", "onnx"])
def test_page_self_test_in_headless_browser(files, tmp_path, which):
    """Open the page with #selftest: it exercises every panel, search, views and SVG export."""
    page = tmp_path / f"{which}.html"
    save_html(load_graph(files[which], profile=2 if which == "axm" else False), str(page))
    proc = subprocess.run([_chrome(), "--headless=new", "--disable-gpu", "--no-first-run",
                           f"--user-data-dir={tmp_path / 'profile'}", "--virtual-time-budget=8000", "--dump-dom",
                           page.as_uri() + "#selftest"], capture_output=True, encoding="utf-8", timeout=120)
    assert 'id="selftest"' in proc.stdout, proc.stderr[-2000:]
    res = json.loads(proc.stdout.split('id="selftest" hidden="">', 1)[1].split("</pre>", 1)[0]
                     .replace("&quot;", '"').replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))
    assert res["ok"] and res["errors"] == [], res
    assert res["nodes"] > 3 and res["svg_bytes"] > 2000 and res["panels"] > 10
    assert res.get("profile") is (True if which == "axm" else None)
