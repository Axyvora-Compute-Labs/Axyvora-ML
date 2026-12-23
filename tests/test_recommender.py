"""Recommender systems: sparse embeddings/optimizers, feature columns, models, ranking metrics."""

import os
import subprocess
import sys

import numpy as np
import pytest

import axyvora as ax
from axyvora import recommender as rs

R = np.random.default_rng(0)


def test_sparse_lookup_records_rows_without_dense_gradient():
    emb = rs.SparseEmbedding(1000, 4)
    ids = np.array([[3, 7, 3], [999, 7, 0]])
    out = emb(ids)
    np.testing.assert_array_equal(out.numpy(), emb.weight.numpy()[ids])
    (out * ax.tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))).sum().backward()
    assert emb.weight.grad is None  # no dense (1000 x 4) gradient
    uniq, rows = emb.sparse_grad()
    np.testing.assert_array_equal(uniq, [0, 3, 7, 999])
    g = np.arange(24, dtype=np.float32).reshape(6, 4)
    np.testing.assert_allclose(rows[1], g[0] + g[2])  # id 3 used twice: rows summed
    np.testing.assert_allclose(rows[2], g[1] + g[4])
    with pytest.raises(IndexError):
        emb([1000])


def test_sparse_sgd_equals_dense_sgd_on_touched_rows():
    emb = rs.SparseEmbedding(50, 3)
    w0 = emb.weight.numpy().copy()
    ids = R.integers(0, 50, 20)
    target = R.standard_normal((20, 3)).astype(np.float32)
    opt = rs.SparseSGD([emb], lr=0.5)
    ((emb(ids) - ax.tensor(target)) ** 2).sum().backward()
    opt.step()
    dense = ax.tensor(w0, requires_grad=True)
    ((dense[ids] - ax.tensor(target)) ** 2).sum().backward()
    np.testing.assert_allclose(emb.weight.numpy(), w0 - 0.5 * dense.grad.numpy(), rtol=1e-6, atol=1e-7)


def test_sparse_adam_matches_torch_sparse_adam():
    torch = pytest.importorskip("torch")
    emb = rs.SparseEmbedding(30, 4)
    t_emb = torch.nn.Embedding(30, 4, sparse=True)
    t_emb.weight.data = torch.tensor(emb.weight.numpy().copy())
    opt, t_opt = rs.SparseAdam([emb], lr=0.01), torch.optim.SparseAdam(t_emb.parameters(), lr=0.01)
    for step in range(5):
        ids = R.integers(0, 10 + 4 * step, 12)  # different rows each step (lazy updates)
        tgt = R.standard_normal((12, 4)).astype(np.float32)
        opt.zero_grad()
        ((emb(ids) - ax.tensor(tgt)) ** 2).sum().backward()
        opt.step()
        t_opt.zero_grad()
        ((t_emb(torch.tensor(ids)) - torch.tensor(tgt)) ** 2).sum().backward()
        t_opt.step()
    np.testing.assert_allclose(emb.weight.numpy(), t_emb.weight.detach().numpy(), rtol=1e-5, atol=1e-6)
    ada = rs.SparseAdagrad([emb], lr=0.1)
    before = emb.weight.numpy().copy()
    (emb([5]) ** 2).sum().backward()
    ada.step()
    assert np.all(emb.weight.numpy()[np.arange(30) != 5] == before[np.arange(30) != 5])


def test_embedding_bag_modes():
    bag = rs.EmbeddingBag(20, 3, mode="mean")
    ids = np.array([[1, 2, 0], [4, 0, 0]])
    mask = np.array([[1, 1, 0], [1, 0, 0]])
    w = bag.table.weight.numpy()
    np.testing.assert_allclose(bag(ids, mask).numpy(), [(w[1] + w[2]) / 2, w[4]], rtol=1e-6)
    bag.mode = "sum"
    np.testing.assert_allclose(bag(ids, mask).numpy(), [w[1] + w[2], w[4]], rtol=1e-6)
    bag.mode = "max"
    np.testing.assert_allclose(bag(ids, mask).numpy(), [np.maximum(w[1], w[2]), w[4]], rtol=1e-6)
    with pytest.raises(ValueError):
        rs.EmbeddingBag(5, 2, mode="median")


def test_factorization_machine_equals_brute_force():
    fm = rs.FactorizationMachine([5, 7, 3], dim=4)
    for t in (fm.v, fm.w):
        t.weight.data = R.standard_normal(t.weight.shape).astype(np.float32)
    ids = fm.offsets(np.array([[1, 6, 2], [0, 0, 0]]))
    out = fm(ids).numpy()
    v, w = fm.v.weight.numpy(), fm.w.weight.numpy()[:, 0]
    for b in range(2):
        f = ids[b]
        pair = sum(v[f[i]] @ v[f[j]] for i in range(3) for j in range(i + 1, 3))
        np.testing.assert_allclose(out[b], w[f].sum() + pair, rtol=1e-5)


def test_feature_columns_and_dense_features():
    data = {"age": np.array([20.0, 30.0, np.nan, 50.0]), "country": np.array(["in", "us", "in", "fr"]),
            "device": np.array(["ios", "web", "android", "ios"]), "income": np.array([1.0, 5.0, 3.0, 10.0])}
    space = rs.FeatureSpace([
        rs.NumericColumn("age", fill_value=40.0), rs.NumericColumn("income", normalize="minmax"),
        rs.CategoricalColumn("country", num_oov=2, embedding_dim=3), rs.HashedColumn("device", 16),
        rs.BucketizedColumn("income_b", boundaries=[2.0, 6.0]), rs.CrossedColumn(["country", "device"], 32)])
    data["income_b"] = data["income"]
    space.fit(data)
    feats = space.transform(data)
    num = feats["numeric"]
    assert num.shape == (4, 2) and abs(num[:, 0].mean()) < 1e-6 and num[:, 1].min() == 0 and num[:, 1].max() == 1
    assert feats["country"].tolist() == [1, 2, 1, 0]  # sorted vocabulary: fr, in, us
    unseen = space.columns[2].transform({"country": np.array(["jp", "jp"])})
    assert unseen[0] == unseen[1] and unseen[0] >= 3  # stable OOV bucket
    assert feats["income_b"].tolist() == [0, 1, 1, 2]
    assert np.all(feats["device"] < 16) and np.all(feats["country_x_device"] < 32)
    dense = rs.DenseFeatures(space, default_dim=4)
    out = dense(feats)
    assert out.shape == (4, dense.output_dim) and dense.output_dim == 2 + 3 + 4 + 4 + 4
    with pytest.raises(KeyError):
        rs.FeatureSpace([rs.NumericColumn("missing")]).fit(data)


def test_ranking_metrics_hand_computed():
    rec, rel = [3, 1, 5, 2, 9], {1, 2, 7}
    assert rs.precision_at_k(rec, rel, 5) == 0.4 and rs.recall_at_k(rec, rel, 5) == 2 / 3
    assert rs.hit_rate_at_k(rec, rel, 1) == 0.0 and rs.mrr(rec, rel) == 0.5
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert abs(rs.ndcg_at_k(rec, rel, 5) - dcg / idcg) < 1e-12
    assert abs(rs.average_precision_at_k(rec, rel, 5) - (1 / 2 + 2 / 4) / 3) < 1e-12
    rep = rs.ranking_report([rec, [7]], [rel, {7}], k=5)
    assert rep["hit_rate@5"] == 1.0 and rep["mrr"] == 0.75
    top = rs.recommend_top_k(np.array([[0.1, 0.9, 0.5, 0.7]]), 2, exclude=[[1]])
    assert top.tolist() == [[3, 2]]


def test_splits_and_negative_sampling():
    users = np.array([0, 0, 0, 1, 2, 2])
    train, test = rs.leave_last_out(users, None, timestamps=[5, 9, 1, 3, 2, 8])
    assert test.tolist() == [False, True, False, False, False, True]  # user 1 has one interaction: kept
    neg = rs.sample_negatives([0, 1], {0: {0, 1, 2}, 1: {3}}, num_items=5, n_per_user=20, seed=0)
    assert set(neg[0]) <= {3, 4} and 3 not in set(neg[1])


def _ratings(n_users=60, n_items=40, rank=3):
    u = R.standard_normal((n_users, rank))
    v = R.standard_normal((n_items, rank))
    users, items = np.meshgrid(np.arange(n_users), np.arange(n_items), indexing="ij")
    mask = R.random(users.shape) < 0.5
    return users[mask], items[mask], (u @ v.T)[mask].astype(np.float32)


def test_matrix_factorization_learns_low_rank_ratings():
    users, items, r = _ratings()
    model = rs.MatrixFactorization(60, 40, dim=8, global_mean=float(r.mean()))
    sparse = rs.SparseAdam(model, lr=0.05)
    first = None
    for _ in range(300):
        pred = model(users, items)
        loss = ((pred - ax.tensor(r)) ** 2).mean()
        sparse.zero_grad()
        loss.backward()
        sparse.step()
        first = first if first is not None else float(loss.item())
    assert float(loss.item()) < 0.1 * first
    assert model.score_all([0, 1]).shape == (2, 40)


def test_two_tower_retrieval_beats_random():
    n_users, n_items = 80, 60
    groups_u, groups_i = np.arange(n_users) % 4, np.arange(n_items) % 4
    pairs = [(u, i) for u in range(n_users) for i in range(n_items) if groups_u[u] == groups_i[i]]
    pairs = np.array(pairs)
    model = rs.TwoTower(n_users, n_items, dim=8, hidden=16)
    dense = ax.optim.Adam(rs.dense_parameters(model), lr=1e-2)
    sparse = rs.SparseAdam(model, lr=1e-2)
    for _ in range(150):
        b = pairs[R.integers(0, len(pairs), 64)]
        loss = model.in_batch_loss(b[:, 0], b[:, 1])
        dense.zero_grad()
        sparse.zero_grad()
        loss.backward()
        dense.step()
        sparse.step()
    top = rs.recommend_top_k(model.score_all(np.arange(n_users)), 10)
    rel = [set(np.flatnonzero(groups_i == groups_u[u])) for u in range(n_users)]
    assert rs.ranking_report(top, rel, 10)["precision@10"] > 0.8  # random would be 0.25


class _Clicks(ax.nn.Module):
    """DenseFeatures behind array inputs, the way a served click model uses it."""

    def __init__(self, space):
        super().__init__()
        self.features = rs.DenseFeatures(space, default_dim=4)
        self.out = ax.nn.Linear(self.features.output_dim, 1)

    def forward(self, numeric, city, device):
        return self.out(self.features({"numeric": numeric, "city": city, "device": device}))


def _exportable_models():
    """name -> (model, inputs for a batch of ``n``)."""
    def ids(n, *shape):
        return R.integers(0, 10, (n, *shape))

    space = rs.FeatureSpace([rs.NumericColumn("age"), rs.CategoricalColumn("city"), rs.HashedColumn("device", 10)])
    space.fit({"age": [1.0, 2.0, 4.0], "city": list("abcdefghij")[:3], "device": ["x", "y", "z"]})
    out = {"embedding": (rs.SparseEmbedding(10, 4), lambda n: (ids(n),)),
           "mf": (rs.MatrixFactorization(10, 10, 4, global_mean=0.5), lambda n: (ids(n), ids(n))),
           "fm": (rs.FactorizationMachine([4, 3, 3], dim=4), lambda n: (ids(n, 3),)),
           "two_tower": (rs.TwoTower(10, 10, 4, 8), lambda n: (ids(n), ids(n))),
           "features": (_Clicks(space), lambda n: (R.standard_normal((n, 1)).astype(np.float32),
                                                   R.integers(0, 4, n), ids(n)))}
    for mode in ("sum", "mean", "max"):
        out[f"bag_{mode}"] = (rs.EmbeddingBag(10, 4, mode), lambda n: (ids(n, 5),))
        out[f"bag_{mode}_mask"] = (rs.EmbeddingBag(10, 4, mode),
                                   lambda n: (ids(n, 5), (np.arange(5)[None] < np.arange(n)[:, None]).astype(np.int64)))
    return out


def test_every_model_exports_and_runs_in_a_fresh_process(tmp_path):
    """The table is an ordinary weight at inference: .axm files hold no recommender-specific op or object."""
    names = []
    for name, (model, batch) in _exportable_models().items():
        prog = ax.export(model, batch(4), str(tmp_path / f"{name}.axm"), dynamic_batch=True)
        assert "_SparseLookup" not in prog.graph.op_counts(), name
        for n in (1, 7):  # not the size it was traced with
            x = batch(n)
            np.savez(tmp_path / f"{name}-{n}.npz", want=model(*x).numpy(), **{f"x{i}": a for i, a in enumerate(x)})
        names.append(name)
    code = """
import sys
import numpy as np
from axyvora.deploy import InferenceSession
for name in sys.argv[2:]:
    sess = InferenceSession(f"{sys.argv[1]}/{name}.axm")
    for n in (1, 7):
        with np.load(f"{sys.argv[1]}/{name}-{n}.npz") as z:
            got = sess.run(*[z[k] for k in sorted(z.files) if k != "want"])
            np.testing.assert_allclose(got, z["want"], rtol=1e-6, atol=1e-6, err_msg=f"{name}, batch {n}")
assert "axyvora.recommender" not in sys.modules
print("ran", len(sys.argv) - 2)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path), *names], capture_output=True, text=True, env=env,
                       timeout=300)
    assert r.returncode == 0 and r.stdout.strip() == f"ran {len(names)}", r.stderr


def test_every_model_runs_in_onnx_runtime(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    for name, (model, batch) in _exportable_models().items():
        path = str(tmp_path / f"{name}.onnx")
        ax.onnx.export(model, batch(4), path, dynamic_batch=True)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        for n in (1, 7):
            x = batch(n)
            got = sess.run(None, {i.name: a for i, a in zip(sess.get_inputs(), x)})[0]
            np.testing.assert_allclose(got, model(*x).numpy(), rtol=1e-5, atol=1e-6, err_msg=f"{name}, batch {n}")


def test_functional_gradients_reach_a_sparse_table():
    """``ax.grad`` over parameters passed in by ``functional_call`` used to get zeros for the table."""
    emb = rs.SparseEmbedding(6, 3, std=1.0)
    ids = np.array([[1, 1], [4, 0]])
    params = dict(emb.named_parameters())
    grads = ax.grad(lambda p: (ax.func.functional_call(emb, p, (ids,)) ** 2).sum())(params)
    want = np.zeros((6, 3), np.float32)
    np.add.at(want, ids, 2 * emb.weight.numpy()[ids])
    np.testing.assert_allclose(grads["weight"].numpy(), want, rtol=1e-6)
    assert not emb._pending  # nothing is left behind for a sparse optimizer to apply later


def test_embedding_bag_edge_cases_match_torch():
    torch = pytest.importorskip("torch")
    for mode in ("sum", "mean", "max"):
        bag = rs.EmbeddingBag(8, 3, mode, std=1.0)
        ref = torch.nn.EmbeddingBag(8, 3, mode=mode)
        ref.weight.data = torch.tensor(bag.table.weight.numpy().copy())
        ids, mask = np.array([[1, 2, 5], [3, 0, 0], [0, 0, 0]]), np.array([[1, 1, 1], [1, 0, 0], [0, 0, 0]])
        want = ref(torch.tensor([1, 2, 5, 3]), torch.tensor([0, 3, 4])).detach().numpy()  # the last bag is empty
        for m in (mask, mask.astype(bool), ax.tensor(mask)):
            np.testing.assert_allclose(bag(ids, m).numpy(), want, rtol=1e-6)
        np.testing.assert_allclose(bag(ids).numpy(), ref(torch.tensor(ids)).detach().numpy(), rtol=1e-6)
        assert np.array_equal(bag(np.zeros((2, 0), np.int64)).numpy(), np.zeros((2, 3)))
        with pytest.raises(ValueError, match="mask"):
            bag(ids, mask[:, :1])  # used to divide by the wrong count
        with pytest.raises(TypeError, match="integers"):
            bag(ids + 0.5)  # used to be rounded down
