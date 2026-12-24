"""Edge cases and export of the learning facets: gnn, multimodal, timeseries and llm models."""

import numpy as np
import pytest

import axyvora as ax
from axyvora import finetune, gnn, llm
from axyvora import multimodal as mm
from axyvora import timeseries as ts

R = np.random.default_rng(0)


def _f32(*shape):
    return R.standard_normal(shape).astype(np.float32)


def _tiny_lm(arch="llama", **kw):
    kw = {"vocab_size": 50, "hidden_size": 16, "num_layers": 2, "num_heads": 4, "intermediate_size": 32,
          "max_position_embeddings": 64, "activation": "gelu_new" if arch == "gpt2" else "silu", **kw}
    return llm.CausalLM(llm.LLMConfig(arch=arch, **kw)).eval()


class _Masked(ax.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, mask):
        return self.model(ids, attention_mask=mask)


def _check_export(tmp_path, model, batch, axes, tol=1e-5, onnx=True):
    """``.axm`` and ONNX files give the model's outputs at sizes it was not traced with."""
    prog = ax.export(model, batch(3, 6), str(tmp_path / "m.axm"), dynamic_axes=axes)
    sessions = [ax.InferenceSession(str(tmp_path / "m.axm")).run]
    if onnx:
        ort = pytest.importorskip("onnxruntime")
        sess = ort.InferenceSession(ax.onnx.export(prog), providers=["CPUExecutionProvider"])
        sessions.append(lambda *x: sess.run(None, {i.name: a for i, a in zip(sess.get_inputs(), x)})[0])
    for n, t in ((1, 6), (5, 9)):
        x = batch(n, t)
        for run in sessions:
            np.testing.assert_allclose(run(*x), model(*x).numpy(), atol=tol)


@pytest.mark.parametrize("arch", ["llama", "gpt2"])
def test_language_model_exports_with_dynamic_batch_length_and_mask(tmp_path, arch):
    def ids(n, t):
        return (R.integers(1, 50, (n, t)),)

    def padded(n, t):
        mask = np.ones((n, t), np.int64)
        mask[0, :3] = 0
        return R.integers(1, 50, (n, t)), mask

    dims = {0: "batch", 1: "seq"}
    model = _tiny_lm(arch)
    _check_export(tmp_path, model, ids, {0: dims})
    _check_export(tmp_path, _Masked(model), padded, {0: dims, 1: dims})


def test_lora_models_export_active_merged_and_unloaded(tmp_path):
    model = _tiny_lm()
    finetune.apply_lora(model, r=2)
    for _, layer in finetune.lora_modules(model):
        layer.adapters["default"].lora_B.data[...] = 0.1
    for prepare in (lambda m: m, finetune.merge_lora, finetune.merge_and_unload):
        prepare(model)
        _check_export(tmp_path, model, lambda n, t: (R.integers(0, 50, (n, t)),), {0: {0: "batch", 1: "seq"}})


def test_text_encoder_and_clip_export(tmp_path):
    clip = mm.CLIP(mm.VisionTransformer(8, 4, 3, 16, 1, 2), mm.TextEncoder(50, 16, 1, 2, 12), 8).eval()

    def text(n, t):
        ids = R.integers(1, 50, (n, t))
        ids[0, 2:] = 0  # padding
        return ids

    _check_export(tmp_path, clip.text_encoder, lambda n, t: (text(n, t),), {0: {0: "batch", 1: "seq"}})
    _check_export(tmp_path, clip, lambda n, t: (_f32(n, 3, 8, 8), text(n, t)),
                  {0: {0: "batch"}, 1: {0: "batch", 1: "seq"}}, tol=1e-4)


def test_an_empty_caption_does_not_poison_clip_training():
    clip = mm.CLIP(mm.VisionTransformer(8, 4, 3, 8, 1, 2), mm.TextEncoder(50, 8, 1, 2, 6), 4)
    loss = clip.loss(_f32(2, 3, 8, 8), np.array([[1, 2, 0], [0, 0, 0]]))
    loss.backward()
    assert all(np.isfinite(p.grad.numpy()).all() for p in clip.parameters() if p.grad is not None)
    with pytest.raises(ValueError, match="img_size"):
        clip.encode_image(_f32(1, 3, 16, 16))


# --------------------------------------------------------------------------- #
# graphs
# --------------------------------------------------------------------------- #
class _OnGraph(ax.nn.Module):
    def __init__(self, conv, graph):
        super().__init__()
        self.conv, self.graph = conv, graph

    def forward(self, x):
        return self.conv(x, self.graph)


def test_every_graph_layer_and_pool_exports(tmp_path):
    g = gnn.Graph([[0, 1, 2, 3, 0, 5], [1, 2, 0, 1, 3, 0]], 7)  # nodes 4 and 6 have no edges
    batch = np.array([0, 0, 0, 2, 2, 2, 2])  # graph 1 has no nodes
    x = _f32(7, 4)
    fns = {type(c).__name__ + getattr(c, "aggr", ""): _OnGraph(c, g) for c in (
        gnn.GCNConv(4, 5), gnn.SAGEConv(4, 5), gnn.SAGEConv(4, 5, "max"), gnn.GATConv(4, 5, heads=2))}
    for pool in (gnn.global_add_pool, gnn.global_mean_pool, gnn.global_max_pool):
        fns[pool.__name__] = lambda h, pool=pool: pool(h, batch, 3)
    for name, fn in fns.items():
        prog = ax.export(fn, x, str(tmp_path / "g.axm"))
        np.testing.assert_allclose(prog.session().run(x), fn(ax.tensor(x)).numpy(), rtol=1e-5, atol=1e-6, err_msg=name)


def test_max_aggregation_matches_torch_scatter_reduce():
    torch = pytest.importorskip("torch")
    n, e = 9, 40
    src, dst = R.integers(0, n, e), R.integers(0, n - 2, e)  # the last two nodes receive nothing
    x = R.integers(-3, 3, (n, 4)).astype(np.float32)  # many ties
    a, t = ax.tensor(x, requires_grad=True), torch.tensor(x, requires_grad=True)
    out = gnn._segment_max(a[ax.tensor(src)], dst, n)
    # start below every value: torch's backward counts an initial 0 as a tie even with include_self=False
    start = torch.full((n, 4), -100.0)
    start[n - 2:] = 0
    ref = start.scatter_reduce(0, torch.tensor(dst)[:, None].expand(-1, 4), t[torch.tensor(src)], "amax",
                               include_self=False)
    w = _f32(n, 4)
    (out * ax.tensor(w)).sum().backward()
    (ref * torch.tensor(w)).sum().backward()
    np.testing.assert_array_equal(out.numpy(), ref.detach().numpy())
    np.testing.assert_allclose(a.grad.numpy(), t.grad.numpy(), atol=1e-6)


def test_graph_input_mistakes_are_reported_and_edges_are_not_cached_stale():
    with pytest.raises(ValueError, match="transpose"):
        gnn.Graph([[0, 1], [1, 2], [2, 3]], 4)  # a list of pairs used to be scrambled into other edges
    with pytest.raises(ValueError, match="rows"):
        gnn.Graph([[0], [1]], 4, x=_f32(9, 3))
    with pytest.raises(ValueError, match="some graphs"):
        gnn.batch_graphs([gnn.Graph([[0], [1]], 2), gnn.Graph([[0], [1]], 2, x=_f32(2, 3))])
    g = gnn.Graph([[0, 1, 1], [1, 0, 1]], 3, x=_f32(3, 3), edge_weight=[1.0, 2.0, 5.0])
    before = gnn.gcn_norm(g).to_dense().numpy()
    a = np.array([[1, 2, 0], [1, 5, 0], [0, 0, 1]], np.float64)  # the weighted loop stays, the others get 1
    d = np.diag(a.sum(1) ** -0.5)
    np.testing.assert_allclose(before, d @ a @ d, rtol=1e-6)
    g.edge_weight = np.array([4.0, 2.0, 5.0])
    assert not np.allclose(before, gnn.gcn_norm(g).to_dense().numpy())


def test_pooling_without_a_batch_vector_and_layers_without_edges():
    x = _f32(4, 3)
    np.testing.assert_allclose(gnn.global_max_pool(x, None).numpy(), x.max(0, keepdims=True))
    np.testing.assert_allclose(gnn.global_mean_pool(x, None).numpy(), x.mean(0, keepdims=True), rtol=1e-6)
    g = gnn.Graph(np.zeros((2, 0)), 4, x=x)
    for conv in (gnn.SAGEConv(3, 2, "max"), gnn.GATConv(3, 2, self_loops=False), gnn.GCNConv(3, 2, self_loops=False)):
        with np.errstate(all="raise"):
            assert np.isfinite(conv(x, g).numpy()).all()


# --------------------------------------------------------------------------- #
# time series
# --------------------------------------------------------------------------- #
def test_time_series_mistakes_are_errors_not_wrong_numbers():
    for metric in (ts.mae, ts.rmse, ts.mape, ts.smape):
        with pytest.raises(ValueError, match="shape"):
            metric(np.arange(4.0), np.arange(4.0)[:, None])  # used to compare every pair
    with pytest.raises(ValueError, match="season"):
        ts.seasonal_naive_forecast(np.arange(3.0), 10, season=7)  # used to return 6 values for 10 steps
    with pytest.raises(ValueError, match="season"):
        ts.mase([1.0], [2.0], [1.0, 2.0], season=5)
    with pytest.raises(ValueError, match="NaN"):
        ts.HoltWinters().fit([1.0, np.nan, 3.0])
    assert ts.NBeats(8, 2, 1, 4, 1)(_f32(2, 8)).shape == (2, 2)  # plain arrays, like DLinear


def test_forecasts_without_a_usable_history():
    with pytest.raises(ValueError, match="history is empty"):  # was an empty forecast
        ts.naive_forecast([], 2)
    with pytest.raises(ValueError, match="takes one series"):  # e.g. a data frame with one column
        ts.HoltWinters(4).fit(np.ones((24, 1)))
