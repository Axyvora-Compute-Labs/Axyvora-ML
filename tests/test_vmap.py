"""Batched vmap: equivalence with the per-example loop (values and gradients), fallbacks, coverage."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import batching
from axyvora.func import functional_call
from axyvora.jit.api import trace

R = np.random.default_rng(0)


def f32(*s):
    return R.standard_normal(s).astype(np.float32)


def _same(fun, *args, in_axes=0, out_axes=0, rtol=1e-5, atol=1e-6):
    a = ax.vmap(fun, in_axes, out_axes)(*args)
    b = ax.vmap(fun, in_axes, out_axes, method="loop")(*args)
    for x, y in zip(ax.tree.tree_leaves(a), ax.tree.tree_leaves(b)):
        assert x.shape == y.shape, (x.shape, y.shape)
        np.testing.assert_allclose(x.numpy(), y.numpy(), rtol=rtol, atol=atol)
    return a


CASES = {
    "elementwise": (lambda x, y: ax.tanh(x) * y + ax.exp(-x * x), (f32(5, 3), f32(5, 3))),
    "broadcast_unbatched": (lambda x, w: x[None, :] * w + 1.0, (f32(5, 3), f32(4, 3))),
    "matmul_vec_mat": (lambda x, w: x @ w, (f32(5, 3), f32(3, 4))),
    "matmul_mat_vec": (lambda m, v: m @ v, (f32(5, 4, 3), f32(5, 3))),
    "matmul_vec_vec": (lambda a, b: a @ b, (f32(5, 3), f32(5, 3))),
    "batched_weights": (lambda x, w: F.linear(x, w), (f32(5, 2, 3), f32(5, 4, 3))),
    "reductions": (lambda x: (x.sum(axis=0), x.mean(), x.max(axis=-1, keepdims=True), ax.logsumexp(x, -1),
                              ax.argmax(x, axis=0)), (f32(5, 3, 4),)),
    "softmax_family": (lambda x: (F.softmax(x, axis=0), F.log_softmax(x, -1), ax.cumsum(x, axis=1)), (f32(5, 3, 4),)),
    "shapes": (lambda x: (x.reshape(-1), x.T, x[None, :, None], x.flatten(), ax.squeeze(x[:1], 0),
                          ax.concatenate([x, x * 2], axis=-1), ax.broadcast_to(x[:1], (6, 4))), (f32(5, 3, 4),)),
    "indexing": (lambda x: (x[1:, ::-1], x[0], x[..., 2], x[:, [0, 2]]), (f32(5, 3, 4),)),
    "embedding_lookup": (lambda ids, table: table[ids], (R.integers(0, 7, (5, 3)), f32(7, 2))),
    "take_along": (lambda x, i: ax.take_along_axis(x, i, axis=-1), (f32(5, 3, 4), R.integers(0, 4, (5, 3, 2)))),
    "where_compare": (lambda x, y: ax.where(x > y, x, y * 2), (f32(5, 4), f32(5, 4))),
    "conv": (lambda x, w: F.conv2d(x, w, padding=1), (f32(5, 2, 3, 6, 6), f32(4, 3, 3, 3))),
}
IN_AXES = {"broadcast_unbatched": (0, None), "matmul_vec_mat": (0, None), "embedding_lookup": (0, None),
           "conv": (0, None)}


@pytest.mark.parametrize("name", sorted(CASES))
def test_batched_matches_loop(name):
    fun, args = CASES[name]
    _same(fun, *[ax.tensor(a) for a in args], in_axes=IN_AXES.get(name, 0))


def test_in_axes_out_axes_and_pytrees():
    x = f32(3, 5)  # mapped over axis 1
    out = _same(lambda d: {"s": d["a"] * 2, "t": d["a"].sum()}, {"a": ax.tensor(x)}, in_axes=1, out_axes=0)
    assert out["s"].shape == (5, 3) and out["t"].shape == (5,)
    o = _same(lambda v: v * 3, ax.tensor(x), in_axes=1, out_axes=1)
    assert o.shape == (3, 5)
    c = ax.vmap(lambda v, k: k * 2.0, in_axes=(0, None))(ax.tensor(x), ax.tensor(1.0))  # unbatched output
    assert c.shape == (3,)


def test_per_example_gradients_mlp_are_fully_batched():
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss(p, x, y):
        return F.cross_entropy(functional_call(model, p, (x[None],)), y[None])

    xs, ys = ax.tensor(f32(8, 4)), ax.tensor(R.integers(0, 3, 8))
    g = _same(ax.grad(loss), params, xs, ys, in_axes=(None, 0, 0))
    assert g["0.weight"].shape == (8, 16, 4)
    for i in range(3):  # each row equals the gradient of that example alone
        gi = ax.grad(loss)(params, xs[i], ys[i])
        np.testing.assert_allclose(g["2.weight"].numpy()[i], gi["2.weight"].numpy(), rtol=1e-5, atol=1e-6)
    tr = trace(ax.grad(loss), params, xs[0], ys[0])
    stats = {}
    leaves = ax.tree.tree_leaves(params) + [xs, ys]  # same flattening order as trace()
    batching.run_batched(tr.graph, leaves, [False] * len(params) + [True, True], 8, stats)
    assert "looped" not in stats, stats.get("looped")


def test_per_example_gradients_cnn():
    model = nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 4 * 4, 2))
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss(p, x, y):
        return F.cross_entropy(functional_call(model, p, (x[None],)), y[None])

    g = _same(ax.grad(loss), params, ax.tensor(f32(6, 1, 6, 6)), ax.tensor(R.integers(0, 2, 6)),
              in_axes=(None, 0, 0), rtol=1e-4, atol=1e-5)
    assert g["0.weight"].shape == (6, 4, 1, 3, 3)


def test_gradients_flow_through_vmap():
    w = ax.tensor(f32(3, 2), requires_grad=True)
    x = ax.tensor(f32(6, 3))
    out = ax.vmap(lambda v: ax.tanh(v @ w).sum())(x)
    out.sum().backward()
    ref = ax.tensor(w.numpy(), requires_grad=True)
    ax.tanh(x @ ref).sum().backward()
    np.testing.assert_allclose(w.grad.numpy(), ref.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_fallbacks():
    def data_dependent(v):  # Python control flow on values cannot be traced
        return v * 2 if float(v.sum().item()) > 0 else v * -1

    x = ax.tensor(np.array([[1.0, 2.0], [-3.0, 1.0]], np.float32))
    np.testing.assert_allclose(ax.vmap(data_dependent)(x).numpy(), [[2.0, 4.0], [3.0, -1.0]])
    jitted = ax.jit(lambda v: ax.vmap(lambda r: r * 3)(v))  # vmap inside jit uses the loop
    np.testing.assert_allclose(jitted(x).numpy(), x.numpy() * 3)
    with pytest.raises(ValueError, match="inconsistent"):
        ax.vmap(lambda a, b: a + b)(ax.tensor(f32(3, 2)), ax.tensor(f32(4, 2)))
    with pytest.raises(ValueError):
        ax.vmap(lambda a: a, method="fast")


def test_per_example_gradients_are_faster_than_the_loop():
    import time

    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss(p, x, y):
        return F.cross_entropy(functional_call(model, p, (x[None],)), y[None])

    xs, ys = ax.tensor(f32(128, 32)), ax.tensor(R.integers(0, 10, 128))
    times = {}
    for method in ("auto", "loop"):
        f = ax.vmap(ax.grad(loss), (None, 0, 0), method=method)
        f(params, xs, ys)
        t0 = time.perf_counter()
        for _ in range(3):
            f(params, xs, ys)
        times[method] = time.perf_counter() - t0
    assert times["auto"] < times["loop"] / 3, times
