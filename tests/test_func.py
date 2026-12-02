"""JAX-style function transforms."""

import numpy as np
import pytest

import axyvora as ax


def test_grad_scalar_and_higher_order():
    f = lambda x: x ** 3 + 2 * x
    assert np.isclose(ax.grad(f)(2.0).item(), 3 * 4 + 2)
    assert np.isclose(ax.grad(ax.grad(f))(2.0).item(), 12.0)
    assert np.isclose(ax.grad(ax.grad(ax.grad(f)))(2.0).item(), 6.0)


def test_grad_argnums_and_pytrees():
    def loss(params, x):
        return ((x @ params["w"] + params["b"]) ** 2).sum()

    params = {"w": ax.ones((3, 2)), "b": ax.zeros(2)}
    x = ax.tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    g = ax.grad(loss)(params, x)
    assert set(g) == {"w", "b"}
    out = x.numpy() @ np.ones((3, 2))
    np.testing.assert_allclose(g["w"].numpy(), x.numpy().T @ (2 * out), rtol=1e-6)
    np.testing.assert_allclose(g["b"].numpy(), (2 * out).sum(0), rtol=1e-6)
    gp, gx = ax.grad(loss, argnums=(0, 1))(params, x)
    assert gx.shape == x.shape


def test_value_and_grad_has_aux():
    def f(x):
        y = (x * x).sum()
        return y, {"y": y, "n": 3}

    (val, aux), g = ax.value_and_grad(f, has_aux=True)(ax.tensor([1.0, 2.0]))
    assert np.isclose(val.item(), 5.0)
    assert aux["n"] == 3
    np.testing.assert_allclose(g.numpy(), [2.0, 4.0])
    assert not val.requires_grad


def test_grad_rejects_non_scalar_and_ints():
    with pytest.raises(TypeError):
        ax.grad(lambda x: x * 2)(ax.tensor([1.0, 2.0]))
    with pytest.raises(TypeError):
        ax.grad(lambda x: x * 2)(3)


def test_vjp_and_jvp_agree_with_jacobian():
    rng = np.random.default_rng(0)
    W = ax.tensor(rng.standard_normal((4, 3)), dtype=ax.float64)

    def f(x):
        return ax.tanh(W @ x) * x.sum()

    x = ax.tensor(rng.standard_normal(3), dtype=ax.float64)
    J = ax.jacrev(f)(x).numpy()
    assert J.shape == (4, 3)
    v = rng.standard_normal(3)
    u = rng.standard_normal(4)
    _, jv = ax.jvp(f, (x,), (ax.tensor(v),))
    out, vjp_fn = ax.vjp(f, x)
    (uj,) = vjp_fn(ax.tensor(u))
    np.testing.assert_allclose(jv.numpy(), J @ v, rtol=1e-6)
    np.testing.assert_allclose(uj.numpy(), u @ J, rtol=1e-6)
    eps = 1e-6
    num = (f(x + eps * ax.tensor(v)).numpy() - f(x - eps * ax.tensor(v)).numpy()) / (2 * eps)
    np.testing.assert_allclose(jv.numpy(), num, rtol=1e-5)


def test_hessian_of_quadratic_form():
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    At = ax.tensor(A, dtype=ax.float64)
    f = lambda x: 0.5 * (x @ At @ x)
    H = ax.hessian(f)(ax.tensor([0.3, -0.2], dtype=ax.float64)).numpy()
    np.testing.assert_allclose(H, A, atol=1e-10)


def test_hessian_of_nonlinear_function():
    f = lambda x: (ax.sin(x) * x ** 2).sum()
    x0 = np.array([0.5, 1.2])
    H = ax.hessian(f)(ax.tensor(x0, dtype=ax.float64)).numpy()
    d2 = 2 * np.sin(x0) + 4 * x0 * np.cos(x0) - x0 ** 2 * np.sin(x0)
    np.testing.assert_allclose(H, np.diag(d2), atol=1e-10)


def test_vmap_matches_batched_and_per_example_grads():
    rng = np.random.default_rng(1)
    w = ax.tensor(rng.standard_normal(3), dtype=ax.float64)
    xs = ax.tensor(rng.standard_normal((5, 3)), dtype=ax.float64)
    ys = ax.tensor(rng.standard_normal(5), dtype=ax.float64)

    def loss(w, x, y):
        return (ax.dot(x, w) - y) ** 2

    per_ex = ax.vmap(ax.grad(loss), in_axes=(None, 0, 0))(w, xs, ys)
    assert per_ex.shape == (5, 3)
    resid = xs.numpy() @ w.numpy() - ys.numpy()
    np.testing.assert_allclose(per_ex.numpy(), 2 * resid[:, None] * xs.numpy(), rtol=1e-10)
    out = ax.vmap(lambda x: x * 2, in_axes=1, out_axes=1)(ax.ones((2, 3)))
    assert out.shape == (2, 3)


def test_vmap_pytree_output():
    res = ax.vmap(lambda x: {"a": x.sum(), "b": (x, x * 2)})(ax.ones((4, 3)))
    assert res["a"].shape == (4,)
    assert res["b"][1].shape == (4, 3)


def test_grad_through_vmap():
    f = lambda w: ax.vmap(lambda x: (x * w).sum())(ax.ones((3, 2))).sum()
    np.testing.assert_allclose(ax.grad(f)(ax.ones(2)).numpy(), [3.0, 3.0])


def test_checkpoint_matches_regular_backward():
    rng = np.random.default_rng(2)
    W1 = ax.tensor(rng.standard_normal((4, 4)), requires_grad=True)
    x = ax.tensor(rng.standard_normal((3, 4)), requires_grad=True)

    def block(h):
        return ax.tanh(h @ W1) * 2

    out = ax.checkpoint(block, x)
    out.sum().backward()
    g_ckpt = (x.grad.numpy().copy(), W1.grad.numpy().copy())
    x.grad = None
    W1.grad = None
    block(x).sum().backward()
    np.testing.assert_allclose(g_ckpt[0], x.grad.numpy(), rtol=1e-5)
    np.testing.assert_allclose(g_ckpt[1], W1.grad.numpy(), rtol=1e-5)


def test_gradient_penalty_create_graph():
    # WGAN-GP style: penalty on d/dx of a function with parameters, back-propagated into params
    w = ax.tensor([0.5, -1.0], dtype=ax.float64, requires_grad=True)
    x = ax.tensor([1.0, 2.0], dtype=ax.float64)
    critic = lambda inp: ax.tanh((inp * w).sum())
    gx = ax.grad(critic, create_graph=True)(x)
    penalty = ((gx.norm() - 1.0) ** 2)
    penalty.backward()
    assert w.grad is not None and np.all(np.isfinite(w.grad.numpy()))


def test_random_keys_are_reproducible_and_splittable():
    k = ax.random.key(42)
    a = ax.random.normal(k, (3,))
    b = ax.random.normal(k, (3,))
    np.testing.assert_array_equal(a.numpy(), b.numpy())
    k1, k2 = ax.random.split(k)
    assert not np.allclose(ax.random.normal(k1, (3,)).numpy(), ax.random.normal(k2, (3,)).numpy())
    ax.manual_seed(0)
    r1 = ax.randn(4).numpy()
    ax.manual_seed(0)
    np.testing.assert_array_equal(r1, ax.randn(4).numpy())
    cat = ax.random.categorical(k, ax.tensor([[0.0, 100.0, 0.0]]))
    assert cat.item() == 1


def test_tree_utils():
    from collections import namedtuple

    P = namedtuple("P", "a b")
    tree = {"x": [1, 2, (3, None)], "y": P(4, {"z": 5})}
    leaves, td = ax.tree.tree_flatten(tree)
    assert leaves == [1, 2, 3, 4, 5]
    assert ax.tree.tree_unflatten(td, leaves) == tree
    doubled = ax.tree.tree_map(lambda v: v * 2, tree)
    assert doubled["y"].b["z"] == 10
    assert ax.tree.tree_structure(tree) == ax.tree.tree_structure(doubled)
    assert hash(td) == hash(ax.tree.tree_structure(doubled))
