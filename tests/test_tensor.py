"""Tensor API semantics: creation, dtypes, operators, in-place safety, autograd plumbing."""

import copy
import pickle

import numpy as np
import pytest

import axyvora as ax


def test_creation_dtypes():
    assert ax.tensor([1.0, 2.0]).dtype == np.float32
    assert ax.tensor([1, 2]).dtype == np.int64
    assert ax.tensor([True, False]).dtype == np.bool_
    assert ax.tensor(np.zeros(2, dtype=np.float64)).dtype == np.float64
    assert ax.zeros(2, 3).shape == (2, 3)
    assert ax.ones((2, 3)).dtype == np.float32
    assert ax.full((2,), 7).dtype == np.int64
    assert ax.arange(5).dtype == np.int64
    assert ax.arange(0.0, 1.0, 0.25).shape == (4,)
    assert ax.linspace(0, 1, 5).numpy()[-1] == 1.0
    np.testing.assert_array_equal(ax.eye(3).numpy(), np.eye(3))
    assert ax.zeros_like(ax.ones(3, dtype=ax.float64)).dtype == np.float64


def test_default_dtype_switch():
    ax.set_default_dtype(ax.float64)
    try:
        assert ax.tensor([1.0]).dtype == np.float64
        assert ax.randn(2).dtype == np.float64
    finally:
        ax.set_default_dtype(ax.float32)
    assert ax.tensor([1.0]).dtype == np.float32


def test_tensor_constructor_shares_memory_but_tensor_copies():
    arr = np.ones(3, dtype=np.float32)
    shared = ax.Tensor(arr)
    copied = ax.tensor(arr)
    arr[0] = 5
    assert shared.numpy()[0] == 5
    assert copied.numpy()[0] == 1


def test_weak_scalar_typing():
    x = ax.ones(3)
    assert (x * 2.5).dtype == np.float32
    assert (x + 1).dtype == np.float32
    i = ax.arange(3)
    assert (i + 1).dtype == np.int64
    assert (i * 0.5).dtype == np.float32
    assert (i / 2).dtype == np.float32
    assert ax.exp(i).dtype == np.float32


def test_numpy_interop_operators():
    x = ax.ones(3)
    left = np.ones(3) + x
    assert isinstance(left, ax.Tensor)
    np.testing.assert_allclose(np.asarray(x * 3), [3, 3, 3])


def test_comparison_and_logic():
    x = ax.tensor([1.0, 2.0, 3.0])
    m = (x > 1.5) & (x < 2.5)
    assert m.dtype == np.bool_
    assert m.tolist() == [False, True, False]
    assert (~m).tolist() == [True, False, True]
    assert (x == 2.0).any().item()
    assert x.isfinite().all().item()


def test_indexing_and_setitem():
    x = ax.arange(12).reshape(3, 4)
    assert x[1, 2].item() == 6
    assert x[:, -1].tolist() == [3, 7, 11]
    assert x[x > 9].tolist() == [10, 11]
    assert x[[0, 2]][:, 0].tolist() == [0, 8]
    y = ax.zeros(3)
    y[1] = 5.0
    assert y.tolist() == [0.0, 5.0, 0.0]
    z = y.at[0].set(2.0)
    assert z.tolist() == [2.0, 5.0, 0.0] and y.tolist() == [0.0, 5.0, 0.0]
    assert y.at[1].add(1.0).tolist() == [0.0, 6.0, 0.0]


def test_inplace_on_leaf_requiring_grad_raises():
    w = ax.ones(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="in-place"):
        w.add_(1.0)
    with ax.no_grad():
        w.add_(1.0)
    assert w.tolist() == [2.0, 2.0, 2.0]
    with pytest.raises(RuntimeError):
        w[0] = 3.0


def test_version_counter_detects_modified_saved_tensor():
    a = ax.ones(3, requires_grad=True)
    b = ax.tensor([1.0, 2.0, 3.0])
    y = (a * b).sum()
    b.mul_(2.0)
    with pytest.raises(RuntimeError, match="modified by an in-place"):
        y.backward()


def test_backward_twice_requires_retain_graph():
    x = ax.tensor([1.0, 2.0], requires_grad=True)
    y = (x.exp()).sum()
    y.backward(retain_graph=True)
    y.backward()
    np.testing.assert_allclose(x.grad.numpy(), 2 * np.exp([1.0, 2.0]), rtol=1e-6)
    z = (x * x).sum()
    z.backward()
    with pytest.raises(RuntimeError, match="second time"):
        z.backward()


def test_grad_accumulates_and_non_scalar_needs_gradient():
    x = ax.tensor([1.0, 2.0], requires_grad=True)
    (x * 2).sum().backward()
    (x * 3).sum().backward()
    assert x.grad.tolist() == [5.0, 5.0]
    with pytest.raises(RuntimeError, match="scalar"):
        (x * 2).backward()
    x.grad = None
    (x * 2).backward(ax.tensor([1.0, 10.0]))
    assert x.grad.tolist() == [2.0, 20.0]


def test_hooks_and_retain_grad():
    x = ax.tensor([1.0, 2.0], requires_grad=True)
    h = x * 3
    h.retain_grad()
    remove = x.register_hook(lambda g: g * 10)
    (h * h).sum().backward()
    np.testing.assert_allclose(h.grad.numpy(), [6.0, 12.0])
    np.testing.assert_allclose(x.grad.numpy(), [180.0, 360.0])
    remove()


def test_no_grad_and_detach():
    x = ax.ones(2, requires_grad=True)
    with ax.no_grad():
        y = x * 2
    assert not y.requires_grad
    z = (x * 2).detach()
    assert not z.requires_grad and z.is_leaf

    @ax.no_grad()
    def f(t):
        return t * 3

    assert not f(x).requires_grad


def test_only_float_can_require_grad():
    with pytest.raises(TypeError):
        ax.tensor([1, 2], requires_grad=True)


def test_autograd_grad_unused_input():
    x = ax.ones(2, requires_grad=True)
    y = ax.ones(2, requires_grad=True)
    with pytest.raises(RuntimeError, match="not have been used"):
        ax.autograd.grad((x * 2).sum(), [x, y])
    gx, gy = ax.autograd.grad((x * 2).sum(), [x, y], allow_unused=True)
    assert gy is None and gx.tolist() == [2.0, 2.0]


def test_deep_graph_does_not_hit_recursion_limit():
    x = ax.tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0001
    y.backward()
    assert np.isclose(x.grad.item(), 1.0001 ** 5000, rtol=1e-3)


def test_pickle_and_deepcopy():
    p = ax.Parameter(ax.randn(3))
    q = pickle.loads(pickle.dumps(p))
    assert isinstance(q, ax.Parameter) and q.requires_grad
    np.testing.assert_array_equal(p.numpy(), q.numpy())
    r = copy.deepcopy(p)
    r.data[0] = 100.0
    assert p.numpy()[0] != 100.0


def test_repr_and_conversion():
    x = ax.tensor([[1.0, 2.0]], requires_grad=True)
    assert "requires_grad=True" in repr(x)
    assert "grad_fn=<MulBackward>" in repr(x * 2)
    assert float(ax.tensor(2.5)) == 2.5
    assert int(ax.tensor(3)) == 3
    assert len(ax.ones(4, 2)) == 4
    assert [t.shape for t in ax.ones(2, 3)] == [(3,), (3,)]
    assert f"{ax.tensor(1.23456):.2f}" == "1.23"


def test_shape_helpers():
    x = ax.arange(24).reshape(2, 3, 4)
    assert x.transpose(0, 2).shape == (4, 3, 2)
    assert x.transpose(2, 0, 1).shape == (4, 2, 3)
    assert x.permute(1, 0, 2).shape == (3, 2, 4)
    assert x.flatten(1).shape == (2, 12)
    assert x.unsqueeze(0).squeeze(0).shape == (2, 3, 4)
    assert x.view(6, -1).shape == (6, 4)
    assert x.size(1) == 3 and x.numel() == 24
    assert ax.stack([x, x], axis=1).shape == (2, 2, 3, 4)
    assert ax.cat([x, x], dim=2).shape == (2, 3, 8)
    assert [c.shape for c in x.chunk(2, axis=2)] == [(2, 3, 2), (2, 3, 2)]
    assert x.mT.shape == (2, 4, 3)
    a = np.arange(24).reshape(2, 3, 4)
    for src, dst in [(0, -1), (1, 0), ((0, 1), (2, 0)), (-1, 1)]:
        np.testing.assert_array_equal(ax.moveaxis(ax.tensor(a), src, dst).numpy(), np.moveaxis(a, src, dst))
    assert x.sum(dim=1, keepdim=True).shape == (2, 1, 4)
    v, i = ax.topk(ax.tensor([3.0, 1.0, 2.0]), 2)
    assert v.tolist() == [3.0, 2.0] and i.tolist() == [0, 2]


def test_einsum_and_tensordot_forward():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2, 3, 4)), rng.standard_normal((4, 5))
    np.testing.assert_allclose(ax.einsum("bij,jk->bik", ax.tensor(a), ax.tensor(b)).numpy(),
                               np.einsum("bij,jk->bik", a, b), rtol=1e-5)
    np.testing.assert_allclose(ax.tensordot(ax.tensor(a), ax.tensor(b), axes=1).numpy(),
                               np.tensordot(a, b, axes=1), rtol=1e-5)
    np.testing.assert_allclose(ax.einsum("ij->ji", ax.tensor(b)).numpy(), b.T, rtol=1e-6)


def test_linalg_eager_helpers():
    a = np.array([[4.0, 1.0], [1.0, 3.0]])
    w, v = ax.linalg.eigh(a)
    np.testing.assert_allclose(w.numpy(), np.linalg.eigvalsh(a))
    u, s, vh = ax.linalg.svd(a)
    np.testing.assert_allclose((u.numpy() * s.numpy()) @ vh.numpy(), a, atol=1e-12)
    np.testing.assert_allclose(ax.linalg.matrix_power(ax.tensor(a), 3).numpy(), np.linalg.matrix_power(a, 3))
