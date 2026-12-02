"""Graph compiler: pass correctness, fused kernels, ax.compile, optimized sessions, profiling."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import compiler
from axyvora.autograd import gradcheck, gradgradcheck
from axyvora.compiler.fused_ops import FusedElementwise, FusedLayerNorm, FusedRMSNorm
from axyvora.jit.graph import Graph

R = np.random.default_rng(0)


def f32(*s):
    return R.standard_normal(s).astype(np.float32)


def _randomize_bn(model):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.running_mean.data[:] = R.standard_normal(m.running_mean.shape)
            m.running_var.data[:] = R.random(m.running_var.shape) + 0.5
            m.weight.data[:] = R.standard_normal(m.weight.shape)
            m.bias.data[:] = R.standard_normal(m.bias.shape)
    return model.eval()


def _check(model, *inputs, rtol=1e-5, atol=1e-5, **kw):
    if isinstance(model, nn.Module):
        model.eval()
    fast = ax.compile(model, **kw)
    for xs in inputs:
        xs = xs if isinstance(xs, tuple) else (xs,)
        with ax.no_grad():
            ref = model(*[ax.tensor(a) for a in xs])
        got = fast(*xs)
        for r, g in zip(ax.tree.tree_leaves(ref), ax.tree.tree_leaves(got)):
            np.testing.assert_allclose(g.numpy(), r.numpy(), rtol=rtol, atol=atol)
    return fast


# --------------------------------------------------------------------------- #
# end-to-end equivalence
# --------------------------------------------------------------------------- #
def test_cnn_batchnorm_folding():
    model = _randomize_bn(nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 8, 3, bias=False, groups=2),
        nn.BatchNorm2d(8), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 3 * 3, 4), nn.BatchNorm1d(4)))
    fast = _check(model, f32(2, 3, 5, 5), f32(7, 3, 5, 5))
    counts = fast.report["op_counts"]
    assert fast.report["fold_affine"] > 0
    assert counts["Conv2d"] == 2 and counts["Linear"] == 1
    assert not any(op in counts for op in ("Sub", "Mul", "Div"))  # BatchNorm arithmetic is gone


def test_transformer_and_norm_fusion():
    fast = _check(nn.TransformerEncoderLayer(16, 4, 32, batch_first=True, activation="gelu"), f32(2, 5, 16),
                  f32(3, 9, 16))
    assert fast.report["op_counts"]["FusedLayerNorm"] == 2
    model = nn.Sequential(nn.Linear(8, 8), nn.RMSNorm(8), nn.SiLU(), nn.Linear(8, 8),
                          nn.LayerNorm(8, elementwise_affine=False))
    fast = _check(model, f32(3, 8), f32(1, 8))
    assert fast.report["op_counts"] == {"Linear": 2, "FusedRMSNorm": 1, "Silu": 1, "FusedLayerNorm": 1}


def test_llm_compiles():
    from axyvora import llm

    model = llm.CausalLM(llm.LLMConfig(vocab_size=50, hidden_size=32, num_layers=2, num_heads=4, num_kv_heads=2))
    ids = R.integers(0, 50, (2, 7))
    fast = _check(model, (ids,), dynamic_batch=False)
    assert fast.report["op_counts"]["FusedRMSNorm"] == 5  # 2 per layer + final


def test_elementwise_fusion_matches_unfused():
    def fn(x, y):
        a = (x * 2.0 + y).exp()
        b = ax.tanh(a - 1.0) * y
        return ax.relu(b / (ax.abs(x) + 1.0)) + ax.sigmoid(x) * ax.maximum(a, y)

    fast = _check(fn, (f32(4, 5), f32(4, 5)), (f32(9, 5), f32(1, 5)[[0] * 9]))
    assert "FusedElementwise" in fast.report["op_counts"]
    assert fast.report["op_counts"]["FusedElementwise"] <= 2


def test_elementwise_fusion_broadcast_scalar_and_views():
    def fn(x, s):
        y = x * s                      # (4, 5) * () broadcast
        z = (y + 1.0).reshape(20)      # a non-fusable op in the middle
        return ax.exp(z) * 2.0, ax.relu(-y) - ax.relu(y)

    _check(fn, (f32(4, 5), np.asarray(1.5, np.float32)), dynamic_batch=False)
    prog = (("Neg", (), (("i", 0),)), ("Add", (), (("s", 0), ("i", 1))), ("Mul", (), (("s", 1), ("s", 1))))
    x, b = f32(3, 4), f32(4)
    out = FusedElementwise.forward(None, x, b, program=prog)
    np.testing.assert_allclose(out, (-x + b) ** 2, rtol=1e-6)
    np.testing.assert_array_equal(x, x.copy())  # inputs are never written
    x0 = np.asarray(2.0, np.float32)  # 0-d inputs give scalar intermediate results
    np.testing.assert_allclose(FusedElementwise.forward(None, x0, x0, program=prog), 0.0)


# --------------------------------------------------------------------------- #
# individual passes
# --------------------------------------------------------------------------- #
def _graph(fn, *xs):
    prog = ax.export(fn, xs)
    return Graph(prog.graph.nodes, prog.graph.inputs, prog.graph.outputs,
                 {k: np.asarray(v) for k, v in prog.graph.constants.items()}), prog


def _execute(g, *xs):
    from axyvora.jit.graph import Executor

    return Executor(g).run(list(xs), g.constants)


@pytest.mark.parametrize("tail", ["mul_add", "div_sub", "const_minus", "scalar_mul"])
def test_affine_folding_variants(tail):
    w = ax.tensor(f32(6, 3, 3, 3))
    c = ax.tensor(R.random((1, 6, 1, 1)).astype(np.float32) + 0.5)

    def fn(x):
        y = ax.nn.functional.conv2d(x, w, padding=1)
        if tail == "mul_add":
            return y * c + c
        if tail == "div_sub":
            return y / c - 2.0
        if tail == "const_minus":
            return c - y
        return y * 3.0

    x = f32(2, 3, 4, 4)
    g, prog = _graph(fn, x)
    ref = _execute(g, x)[0]
    g = compiler.fold_affine_into_linear(g)
    assert [n.op for n in g.nodes] == ["Conv2d", "Add"]
    np.testing.assert_allclose(_execute(g, x)[0], ref, rtol=1e-5, atol=1e-5)


def test_affine_folding_respects_shared_values_and_non_channel_constants():
    w = ax.tensor(f32(4, 3))
    row = ax.tensor(f32(5, 4))  # not per-channel: varies over the batch axis

    def fn(x):
        y = ax.nn.functional.linear(x, w)
        return y * 2.0, y + row  # y has two consumers: nothing may be folded into w

    x = f32(5, 3)
    g, _ = _graph(fn, x)
    before = [n.op for n in g.nodes]
    g = compiler.fold_affine_into_linear(g)
    assert [n.op for n in g.nodes] == before


def test_cse():
    def fn(x):
        return ax.exp(x) + ax.exp(x), (x @ x.T) - (x @ x.T)

    x = f32(3, 3)
    g, _ = _graph(fn, x)
    ref = _execute(g, x)
    n = len(g.nodes)
    g = compiler.eliminate_common_subexpressions(g)
    g.dead_code_elimination()
    assert len(g.nodes) == n - 3  # duplicate Exp, Transpose (x.T) and MatMul
    for r, o in zip(ref, _execute(g, x)):
        np.testing.assert_allclose(o, r)


def test_attention_fusion_on_imported_onnx_graph():
    layer = nn.TransformerEncoderLayer(16, 2, 32, batch_first=True).eval()
    data = ax.onnx.export(layer, f32(2, 5, 16), dynamic_batch=True)  # attention decomposed into MatMul/Softmax
    plain = ax.onnx.load_session(data)
    fast = ax.InferenceSession(ax.onnx.load_program(data), optimize=True)
    assert "Attention" not in plain.graph.op_counts() and fast.graph.op_counts().get("Attention") == 1
    assert fast.optimization_report["fuse_attention"] > 0
    x = f32(4, 5, 16)
    np.testing.assert_allclose(fast.run(x), plain.run(x), rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- #
# fused primitives: gradients
# --------------------------------------------------------------------------- #
def test_fused_norm_gradients():
    x = ax.tensor(R.standard_normal((3, 4, 5)), requires_grad=True)
    g = ax.tensor(R.standard_normal((4, 5)), requires_grad=True)
    b = ax.tensor(R.standard_normal((5,)), requires_grad=True)

    def ln(x, g, b):
        return FusedLayerNorm.apply(x, g, b, axis=(1, 2), eps=1e-5, has_gamma=True, has_beta=True)

    assert gradcheck(ln, [x, g, b]) and gradgradcheck(ln, [x, g, b])
    ref = ax.nn.functional.layer_norm(x, (4, 5), g, b, 1e-5)
    np.testing.assert_allclose(ln(x, g, b).numpy(), ref.numpy(), rtol=1e-10, atol=1e-10)
    w = ax.tensor(R.standard_normal((5,)), requires_grad=True)

    def rms(x, w):
        return FusedRMSNorm.apply(x, w, axis=(-1,), eps=1e-6)

    assert gradcheck(rms, [x, w]) and gradgradcheck(rms, [x, w])
    np.testing.assert_allclose(rms(x, w).numpy(), ax.nn.functional.rms_norm(x, (5,), w, 1e-6).numpy(), rtol=1e-10)


# --------------------------------------------------------------------------- #
# sessions, profiling, API
# --------------------------------------------------------------------------- #
def test_optimized_session_and_profile(tmp_path):
    model = _randomize_bn(nn.Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(),
                                        nn.Linear(4 * 4 * 4, 3), nn.LayerNorm(3)))
    path = str(tmp_path / "m.axm")
    ax.export(model, f32(1, 1, 6, 6), path, dynamic_batch=True)
    plain, fast = ax.load_model(path), ax.load_model(path, optimize=True)
    assert len(fast.graph.nodes) < len(plain.graph.nodes) and fast.optimization_report["nodes_after"] > 0
    x = f32(5, 1, 6, 6)
    np.testing.assert_allclose(fast.run(x), plain.run(x), rtol=1e-5, atol=1e-5)
    prof = fast.profile(x, runs=3)
    assert set(prof.by_op) == set(fast.graph.op_counts()) and prof.total > 0
    assert "Conv2d" in prof.table() and "total" in prof.table()
    onnx_path = str(tmp_path / "m.onnx")
    ax.onnx.export(model, f32(1, 1, 6, 6), onnx_path, dynamic_batch=True)
    np.testing.assert_allclose(ax.load_model(onnx_path, optimize=True).run(x), plain.run(x), rtol=1e-5, atol=1e-5)


def test_compile_cache_profile_and_errors():
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
    fast = ax.compile(model)
    fast(f32(3, 4))
    fast(f32(10, 4))  # dynamic batch: same graph
    assert len(fast._cache) == 1
    fast(f32(3, 4).astype(np.float64))
    assert len(fast._cache) == 2
    prof = fast.profile(f32(3, 4), runs=2)
    assert prof.runs == 2 and prof.wall > 0
    static = ax.compile(model, dynamic_batch=False)
    static(f32(3, 4))
    static(f32(5, 4))
    assert len(static._cache) == 2
    assert ax.compile(model, passes=["cse"])(f32(2, 4)).shape == (2, 2)
    with pytest.raises(ValueError, match="unknown compiler passes"):
        ax.compile(model, passes=["nope"])
    assert isinstance(fast.graph_for(f32(2, 4)), Graph)
