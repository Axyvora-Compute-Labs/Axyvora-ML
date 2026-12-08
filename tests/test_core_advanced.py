"""Milestone 1 of the advanced-capabilities plan: dynamic graphs in jit (guards), op-level autocast,
gradient checkpointing, sparse tensors and the custom-operator SDK."""

import tracemalloc
import warnings

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import sparse
from axyvora.autograd import gradcheck


# --------------------------------------------------------------------------- #
# dynamic graphs: guarded jit specialisation
# --------------------------------------------------------------------------- #
def test_jit_branch_specializations_are_cached_and_correct():
    calls = []

    @ax.jit
    def f(x):
        calls.append(1)
        return x * 2 if x.sum() > 0 else -x

    pos, neg = ax.ones(3), -ax.ones(3)
    for _ in range(3):
        np.testing.assert_allclose(f(pos).numpy(), 2 * np.ones(3))
        np.testing.assert_allclose(f(neg).numpy(), np.ones(3))
    assert len(calls) == 2 and f.num_specializations == 2  # traced once per branch, then replayed
    assert f.stats["hits"] == 6


def test_jit_data_dependent_loops():
    @ax.jit
    def newton_sqrt(y):
        x = y
        while (x * x - y).abs().max() > 1e-9:
            x = 0.5 * (x + y / x)
        return x

    for v in (2.0, 9.0, 2.0, 1e6, 9.0):
        np.testing.assert_allclose(newton_sqrt(ax.tensor(np.array([v]))).numpy(), np.sqrt(v), rtol=1e-9)
    assert newton_sqrt.num_specializations == 3

    @ax.jit
    def repeat_add(x, n):
        for _ in range(int(n)):
            x = x + 1
        return x

    assert repeat_add(ax.zeros(2), ax.tensor(np.array(3))).numpy().tolist() == [3, 3]
    assert repeat_add(ax.zeros(2), ax.tensor(np.array(5))).numpy().tolist() == [5, 5]


def test_jit_falls_back_to_eager_after_too_many_paths():
    g = ax.jit(lambda x: x * float(x.sum()), max_specializations=2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        outs = [g(ax.tensor(np.array([float(i)]))).item() for i in range(5)]
    assert outs == [0.0, 1.0, 4.0, 9.0, 16.0]
    assert g.stats["eager"] >= 1 and any("eagerly" in str(x.message) for x in w)


def test_export_stays_strict():
    from axyvora.jit.tracer import ConcretizationError

    with pytest.raises(ConcretizationError):
        ax.export(lambda x: x if x.sum() > 0 else -x, ax.ones(3))


# --------------------------------------------------------------------------- #
# autocast
# --------------------------------------------------------------------------- #
def test_autocast_policy_and_fp32_gradients():
    ax.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 4))
    x = ax.tensor(np.random.default_rng(0).standard_normal((8, 16)).astype(np.float32))
    y_ref = m(x).numpy()
    with ax.amp.autocast():
        h = m[0](x)
        y = m(x)
        p = ax.softmax(y, axis=-1)
        loss = nn.functional.cross_entropy(y, ax.tensor(np.arange(8) % 4))
    assert h.dtype == np.float16 and y.dtype == np.float16
    assert p.dtype == np.float32 and loss.dtype == np.float32
    np.testing.assert_allclose(y.numpy().astype(np.float32), y_ref, atol=3e-3)
    loss.backward()
    assert m[0].weight.dtype == np.float32 and m[0].weight.grad.dtype == np.float32
    assert ax._state.STATE.autocast is None  # restored on exit


def test_autocast_matches_torch_autocast():
    torch = pytest.importorskip("torch")
    ax.manual_seed(1)
    m = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 4))
    tm = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4))
    for p, q in zip(m.parameters(), tm.parameters()):
        q.data = torch.tensor(p.numpy())
    x = np.random.default_rng(1).standard_normal((8, 16)).astype(np.float32)
    with ax.amp.autocast():
        y = m(ax.tensor(x)).numpy()
    with torch.autocast("cpu", dtype=torch.float16):
        ty = tm(torch.tensor(x))
    assert str(ty.dtype) == "torch.float16" and y.dtype == np.float16
    np.testing.assert_allclose(y.astype(np.float32), ty.float().detach().numpy(), atol=2e-3)


def test_autocast_disabled_decorator_and_cache():
    ac = ax.amp.autocast(enabled=False)
    with ac:
        assert (ax.ones((2, 2)) @ ax.ones((2, 2))).dtype == np.float32
    w = nn.Parameter(np.ones((4, 4), np.float32))
    cast = ax.amp.autocast()

    @cast
    def f(x):
        return (x @ w) @ w

    assert f(ax.ones((1, 4))).dtype == np.float16
    with pytest.raises(ValueError):
        ax.amp.autocast(dtype=np.int32)


def test_float16_products_run_on_the_float32_blas():
    """float16 GEMMs (matmul, linear, einsum, conv, attention) keep their dtype and equal a float32
    product rounded to float16, instead of running NumPy's scalar float16 loop."""
    rng = np.random.default_rng(0)

    def h(*shape):
        return rng.standard_normal(shape).astype(np.float16)

    a, b = h(16, 32), h(32, 8)
    ref = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
    out = (ax.tensor(a) @ ax.tensor(b)).numpy()
    assert out.dtype == np.float16 and np.array_equal(out, ref)
    e = ax.einsum("ij,jk->ik", ax.tensor(a), ax.tensor(b)).numpy()
    assert e.dtype == np.float16 and np.array_equal(e, ref)
    w, bias = h(8, 32), h(8)
    y = nn.functional.linear(ax.tensor(a), ax.tensor(w), ax.tensor(bias)).numpy()
    assert y.dtype == np.float16
    np.testing.assert_allclose(y.astype(np.float32), a.astype(np.float32) @ w.astype(np.float32).T + bias,
                               rtol=1e-2, atol=1e-2)
    x, k = h(2, 3, 8, 8), h(4, 3, 3, 3)
    c16 = nn.functional.conv2d(ax.tensor(x), ax.tensor(k)).numpy()
    c32 = nn.functional.conv2d(ax.tensor(x.astype(np.float32)), ax.tensor(k.astype(np.float32))).numpy()
    assert c16.dtype == np.float16
    np.testing.assert_allclose(c16.astype(np.float32), c32, rtol=1e-2, atol=1e-2)
    q = h(2, 4, 5, 8)
    s16 = nn.functional.scaled_dot_product_attention(ax.tensor(q), ax.tensor(q), ax.tensor(q)).numpy()
    s32 = nn.functional.scaled_dot_product_attention(*(ax.tensor(q.astype(np.float32)),) * 3).numpy()
    assert s16.dtype == np.float16
    np.testing.assert_allclose(s16.astype(np.float32), s32, atol=1e-2)
    assert (ax.tensor(a) @ ax.tensor(b.astype(np.float32))).dtype == np.float32  # NumPy promotion is kept
    ta, tb = ax.tensor(a, requires_grad=True), ax.tensor(b, requires_grad=True)
    (ta @ tb).sum().backward()
    assert ta.grad.dtype == np.float16 and tb.grad.dtype == np.float16


# --------------------------------------------------------------------------- #
# gradient checkpointing
# --------------------------------------------------------------------------- #
def _llm_peak(ckpt):
    from axyvora.llm import CausalLM, LLMConfig

    ax.manual_seed(0)
    cfg = LLMConfig(arch="llama", vocab_size=64, hidden_size=64, intermediate_size=160, num_layers=6, num_heads=4,
                    num_kv_heads=2, max_position_embeddings=256)
    m = CausalLM(cfg).train()
    if ckpt:
        m.gradient_checkpointing_enable()
    ids = np.random.default_rng(0).integers(0, 64, (2, 129))
    tracemalloc.start()
    tracemalloc.reset_peak()
    logits = m(ids[:, :-1])
    loss = nn.functional.cross_entropy(logits.reshape((-1, 64)), ax.tensor(ids[:, 1:].reshape(-1)))
    loss.backward()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak, loss.item(), {n: p.grad.numpy().copy() for n, p in m.named_parameters()}


def test_llm_gradient_checkpointing_saves_memory_with_identical_gradients():
    peak0, loss0, g0 = _llm_peak(False)
    peak1, loss1, g1 = _llm_peak(True)
    assert loss0 == loss1
    for k in g0:
        np.testing.assert_array_equal(g0[k], g1[k])
    assert peak1 < 0.6 * peak0


def test_checkpoint_sequential_and_module_switch():
    ax.manual_seed(0)
    layers = [nn.Linear(8, 8) for _ in range(6)]
    seq = nn.Sequential(*[m for pair in zip(layers, [nn.Tanh() for _ in layers]) for m in pair])
    x = ax.tensor(np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32))  # no grad on the input
    seq(x).sum().backward()
    ref = [p.grad.numpy().copy() for p in seq.parameters()]
    seq.zero_grad()
    seq.gradient_checkpointing_enable(segments=3)
    seq(x).sum().backward()
    for a, p in zip(ref, seq.parameters()):
        np.testing.assert_allclose(p.grad.numpy(), a, rtol=1e-6, atol=1e-7)  # parameters still get gradients
    seq.gradient_checkpointing_disable()
    out = ax.func.checkpoint_sequential(list(seq), 2, x)
    np.testing.assert_allclose(out.numpy(), seq(x).numpy())


def test_transformer_encoder_checkpointing():
    ax.manual_seed(0)
    enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0), num_layers=3)
    x = ax.tensor(np.random.default_rng(0).standard_normal((2, 5, 16)).astype(np.float32))
    enc(x).sum().backward()
    ref = [p.grad.numpy().copy() for p in enc.parameters()]
    enc.zero_grad()
    enc.gradient_checkpointing_enable()
    enc(x).sum().backward()
    for a, p in zip(ref, enc.parameters()):
        np.testing.assert_allclose(p.grad.numpy(), a, rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------- #
# sparse tensors
# --------------------------------------------------------------------------- #
def _random_sparse(n=40, m=30, nnz=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.integers(0, n, nnz), rng.integers(0, m, nnz)])
    vals = rng.standard_normal(nnz)
    dense = np.zeros((n, m))
    np.add.at(dense, (idx[0], idx[1]), vals)
    return idx, vals, dense


@pytest.mark.parametrize("backend", ["scipy", "numpy"])
def test_spmm_forward_backward(backend, monkeypatch):
    if backend == "numpy":
        monkeypatch.setattr(sparse, "_sp", None)
    elif sparse._sp is None:
        pytest.skip("SciPy not installed")
    idx, vals, dense = _random_sparse()
    A = sparse.coo_tensor(idx, vals, dense.shape, requires_grad=True)
    X = ax.tensor(np.random.default_rng(1).standard_normal((30, 5)), requires_grad=True)
    y = A @ X
    np.testing.assert_allclose(y.numpy(), dense @ X.numpy(), atol=1e-12)
    (y ** 2).sum().backward()
    g = 2 * dense @ X.numpy()
    np.testing.assert_allclose(X.grad.numpy(), dense.T @ g, atol=1e-10)
    np.testing.assert_allclose(A.values.grad.numpy(), (g[idx[0]] * X.numpy()[idx[1]]).sum(1), atol=1e-10)
    v = np.random.default_rng(2).standard_normal(30)
    np.testing.assert_allclose((A @ v).numpy(), dense @ v, atol=1e-12)


def test_spmm_gradcheck_including_second_order():
    idx, vals, _ = _random_sparse(12, 10, 40)
    A = sparse.coo_tensor(idx, vals, (12, 10))
    x = ax.tensor(np.random.default_rng(3).standard_normal((10, 3)))
    assert gradcheck(lambda v, x: sparse.mm(A.with_values(v), x).tanh(), (ax.tensor(vals, requires_grad=True),
                                                                         ax.tensor(x.numpy(), requires_grad=True)))
    from axyvora.autograd import gradgradcheck

    assert gradgradcheck(lambda v: (sparse.mm(A.with_values(v), x) ** 2).sum(), (ax.tensor(vals, requires_grad=True),))


def test_sparse_conversions_and_algebra():
    idx, vals, dense = _random_sparse()
    A = sparse.coo_tensor(idx, vals, dense.shape)
    np.testing.assert_allclose(A.to_dense().numpy(), dense)
    C = A.coalesce()
    assert C.nnz == len({(r, c) for r, c in idx.T}) and C.is_coalesced
    np.testing.assert_allclose(C.to_dense().numpy(), dense)
    np.testing.assert_allclose(A.to_csr().to_scipy().toarray() if sparse._sp else dense, dense)
    np.testing.assert_allclose((A + A).to_dense().numpy(), 2 * dense)
    np.testing.assert_allclose((A * 3).to_dense().numpy(), 3 * dense)
    np.testing.assert_allclose(A.T.to_dense().numpy(), dense.T)
    X = np.random.default_rng(4).standard_normal((5, 40))
    np.testing.assert_allclose((ax.tensor(X) @ A).numpy(), X @ dense, atol=1e-12)
    np.testing.assert_allclose(sparse.sum(A, 1).numpy(), dense.sum(1), atol=1e-12)
    np.testing.assert_allclose(sparse.sum(A, 0).numpy(), dense.sum(0), atol=1e-12)
    np.testing.assert_allclose(sparse.from_dense(dense).to_dense().numpy(), dense)
    csr = sparse.csr_tensor([0, 1, 3], [2, 0, 1], [1.0, 2.0, 3.0], (2, 3))
    np.testing.assert_allclose(csr.to_dense().numpy(), [[0, 0, 1], [2, 3, 0]])
    np.testing.assert_allclose(csr.crow_indices, [0, 1, 3])
    np.testing.assert_allclose((sparse.eye(4) @ np.arange(4.0)).numpy(), np.arange(4.0))
    with pytest.raises(ValueError):
        sparse.coo_tensor([[0], [5]], [1.0], (2, 2))


@pytest.mark.filterwarnings("ignore:Sparse invariant checks:UserWarning")  # PyTorch's own notice
def test_sparse_matches_torch_sparse():
    torch = pytest.importorskip("torch")
    idx, vals, dense = _random_sparse()
    A = sparse.coo_tensor(idx, vals, dense.shape, requires_grad=True)
    X = np.random.default_rng(5).standard_normal((30, 4))
    y = A @ ax.tensor(X)
    ta = torch.sparse_coo_tensor(torch.tensor(idx), torch.tensor(vals), dense.shape)
    np.testing.assert_allclose(y.numpy(), torch.sparse.mm(ta, torch.tensor(X)).numpy(), atol=1e-12)


# --------------------------------------------------------------------------- #
# custom-operator SDK
# --------------------------------------------------------------------------- #
K = 0.7978845608028654


def _make_bias_gelu(name):
    @ax.library.custom_op(name)
    def bias_gelu(x, b, *, scale=1.0):
        h = x + b
        return (scale * 0.5 * h * (1 + np.tanh(K * (h + 0.044715 * h ** 3)))).astype(x.dtype)

    @bias_gelu.register_backward
    def _(ctx, g):
        x, b = ctx.inputs
        h = x + b
        t = ax.tanh(K * (h + 0.044715 * h ** 3))
        dh = ctx.attrs["scale"] * (0.5 * (1 + t) + 0.5 * h * (1 - t * t) * K * (1 + 3 * 0.044715 * h * h))
        gh = g * dh
        return gh, gh.sum(axis=0)

    return bias_gelu


def test_custom_op_end_to_end(tmp_path):
    op = _make_bias_gelu("testlib::bias_gelu")
    x = np.random.default_rng(0).standard_normal((4, 6)).astype(np.float32)
    b = np.linspace(-1, 1, 6).astype(np.float32)
    report = ax.library.opcheck(op, x, b, scale=2.0)
    assert set(report) == {"forward", "attrs", "gradients", "jit", "export", "onnx"}
    assert "custom domain 'testlib'" in report["onnx"]
    assert "testlib::bias_gelu" in ax.library.list_ops()
    # the op is one node in exported graphs and in ONNX (custom domain declared in opset_import)
    prog = ax.export(lambda a, c: op(a, c, scale=2.0), (x, b))
    assert [n.op for n in prog.graph.nodes] == ["testlib::bias_gelu"]
    onnx = pytest.importorskip("onnx")
    model = onnx.load_from_string(ax.onnx.export(prog))
    assert {(o.domain, o.version) for o in model.opset_import} >= {("testlib", 1)}
    assert model.graph.node[0].domain == "testlib" and model.graph.node[0].op_type == "bias_gelu"


def test_custom_op_onnx_lowering_runs_in_onnxruntime():
    pytest.importorskip("onnxruntime")
    op = _make_bias_gelu("testlib::bias_gelu_ort")

    @op.register_onnx
    def _(bld, n):
        return bld.node("FastGelu", n.inputs, domain="com.microsoft")

    x = np.random.default_rng(1).standard_normal((3, 5)).astype(np.float32)
    assert "ONNX Runtime matches" in ax.library.opcheck(op, x, np.zeros(5, np.float32), checks=("onnx",))["onnx"]


def test_opcheck_catches_bugs():
    rng = np.random.default_rng(0)
    noisy = ax.library.custom_op("testlib::noisy", lambda x: x + rng.random(x.shape))
    with pytest.raises(ax.library.OpCheckError, match="deterministic"):
        ax.library.opcheck(noisy, np.ones(3))
    wrong = ax.library.custom_op("testlib::square", lambda x: x * x, backward=lambda ctx, g: g * 3 * ctx.inputs[0])
    with pytest.raises(ax.library.OpCheckError, match="finite differences"):
        ax.library.opcheck(wrong, np.ones(3) * 0.5, checks=("gradients",))
    no_grad = ax.library.custom_op("testlib::nograd", lambda x: x + 1)
    assert "skipped" in ax.library.opcheck(no_grad, np.ones(2), checks=("gradients",))["gradients"]
    with pytest.raises(ValueError):
        ax.library.custom_op("MatMul", lambda x: x)


def test_unknown_op_error_mentions_custom_ops():
    from axyvora.jit.graph import resolve_function

    with pytest.raises(KeyError, match="custom_op"):
        resolve_function("nobody::nothing")
