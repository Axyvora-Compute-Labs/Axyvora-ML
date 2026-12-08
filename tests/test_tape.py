"""GradientTape (TensorFlow-style recording on the autograd engine) and Optimizer.apply_gradients."""

import threading

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora.autograd import GradientTape


def _t(values, **kw):
    return ax.tensor(np.asarray(values, dtype=np.float64), **kw)


def test_watch_makes_a_constant_differentiable_only_while_recording():
    x = _t([1.0, 2.0, 3.0])
    with ax.GradientTape() as tape:
        tape.watch(x)
        assert x.requires_grad
        y = (x * x).sum()
    assert not x.requires_grad  # the constant is a constant again
    np.testing.assert_allclose(tape.gradient(y, x).numpy(), [2.0, 4.0, 6.0])
    with pytest.raises(RuntimeError, match="non-persistent"):
        tape.gradient(y, x)
    with pytest.raises(TypeError, match="floating-point"):
        GradientTape().watch(ax.tensor(np.arange(3)))


def test_unwatched_constants_and_unconnected_sources():
    x, z = _t(2.0), _t(5.0)
    with ax.GradientTape(persistent=True) as tape:
        tape.watch(x)
        y = x * x * z  # z is not watched: no gradient for it
    assert tape.gradient(y, z) is None
    np.testing.assert_allclose(tape.gradient(y, z, unconnected_gradients="zero").numpy(), 0.0)
    np.testing.assert_allclose(tape.gradient(y, x).numpy(), 20.0)  # persistent: a second call
    with pytest.raises(ValueError, match="unconnected_gradients"):
        tape.gradient(y, x, unconnected_gradients="nan")


def test_structures_output_gradients_and_vector_targets():
    a, b = _t([1.0, 2.0]), _t([[3.0], [4.0]])
    with ax.GradientTape() as tape:
        tape.watch([a, b])
        out = {"p": a * 2.0, "q": (b * b).sum()}
    grads = tape.gradient(out, {"a": a, "b": [b]}, output_gradients={"p": [1.0, 10.0], "q": 1.0})
    assert set(grads) == {"a", "b"} and isinstance(grads["b"], list)
    np.testing.assert_allclose(grads["a"].numpy(), [2.0, 20.0])
    np.testing.assert_allclose(grads["b"][0].numpy(), [[6.0], [8.0]])
    with ax.GradientTape() as tape:
        tape.watch(a)
        v = a * a  # a vector target is summed
    np.testing.assert_allclose(tape.gradient(v, a).numpy(), [2.0, 4.0])


def test_nested_tapes_give_higher_derivatives():
    x = _t(3.0)
    with ax.GradientTape() as outer:
        outer.watch(x)
        with ax.GradientTape() as inner:
            inner.watch(x)
            y = x ** 3
        dy = inner.gradient(y, x)  # recorded by the outer tape
    np.testing.assert_allclose(dy.numpy(), 27.0)
    np.testing.assert_allclose(outer.gradient(dy, x).numpy(), 18.0)

    with ax.GradientTape(persistent=True) as t2:  # gradient inside the block is recorded by the tape itself
        t2.watch(x)
        y = ax.sin(x)
        dy = t2.gradient(y, x)
    np.testing.assert_allclose(t2.gradient(dy, x).numpy(), -np.sin(3.0))


def test_recording_inside_no_grad_and_stop_recording():
    x = _t([1.0, -2.0])
    with ax.no_grad():
        with ax.GradientTape() as tape:
            tape.watch(x)
            y = (x * x).sum()
            with tape.stop_recording():
                logged = x * 3.0
            assert not logged.requires_grad
        assert not ax.is_grad_enabled()  # the surrounding no_grad is restored
    np.testing.assert_allclose(tape.gradient(y, x).numpy(), [2.0, -4.0])
    with pytest.raises(RuntimeError, match="recording"):
        with tape.stop_recording():
            pass


def test_parameters_and_watch_accessed_variables():
    lin = nn.Linear(3, 2)
    x = ax.randn(4, 3)
    with ax.GradientTape() as tape:
        loss = (lin(x) ** 2).mean()
    gw, gb = tape.gradient(loss, [lin.weight, lin.bias])
    loss2 = (lin(x) ** 2).mean()
    loss2.backward()
    np.testing.assert_allclose(gw.numpy(), lin.weight.grad.numpy(), rtol=1e-6)
    np.testing.assert_allclose(gb.numpy(), lin.bias.grad.numpy(), rtol=1e-6)

    with ax.GradientTape(watch_accessed_variables=False) as tape:
        tape.watch(lin.bias)
        loss = (lin(x) ** 2).mean()
    gw, gb = tape.gradient(loss, [lin.weight, lin.bias])
    assert gw is None and gb is not None


def test_jacobian_matches_jacrev_and_batch_jacobian():
    w = _t(np.random.default_rng(0).normal(size=(3, 2)))
    x = _t(np.random.default_rng(1).normal(size=(4, 3)))

    def f(inp):
        return ax.tanh(inp @ w)

    with ax.GradientTape(persistent=True) as tape:
        tape.watch(x)
        y = f(x)
    jac = tape.jacobian(y, x)
    assert jac.shape == (4, 2, 4, 3)
    np.testing.assert_allclose(jac.numpy(), ax.func.jacrev(f)(x).numpy(), rtol=1e-10, atol=1e-12)
    bj = tape.batch_jacobian(y, x)
    assert bj.shape == (4, 2, 3)
    for i in range(4):
        np.testing.assert_allclose(bj.numpy()[i], jac.numpy()[i, :, i, :], rtol=1e-10)
    unused = _t([1.0])
    assert tape.jacobian(y, unused) is None
    assert tape.jacobian(y, unused, unconnected_gradients="zero").shape == (4, 2, 1)
    with pytest.raises(ValueError, match="batch dimension"):
        tape.batch_jacobian(y, _t(np.ones((3, 3))))


def test_tapes_are_per_thread():
    results = {}

    def work(k):
        x = _t(float(k))
        with ax.GradientTape() as tape:
            tape.watch(x)
            y = x * x * x
        results[k] = float(tape.gradient(y, x).numpy())

    threads = [threading.Thread(target=work, args=(k,)) for k in range(1, 5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == {k: 3.0 * k * k for k in range(1, 5)}


def _pair(seed=0):
    ax.manual_seed(seed)
    a = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
    b = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
    b.load_state_dict(a.state_dict())
    return a, b


@pytest.mark.parametrize("opt_cls", [ax.optim.SGD, ax.optim.AdamW, ax.optim.RMSprop])
def test_apply_gradients_is_backward_plus_step(opt_cls):
    a, b = _pair()
    oa, ob = opt_cls(a.parameters(), lr=0.05), opt_cls(b.parameters(), lr=0.05)
    rng = np.random.default_rng(0)
    for _ in range(5):
        x, y = ax.tensor(rng.normal(size=(16, 4)).astype(np.float32)), ax.tensor(rng.normal(size=(16, 1)).astype(
            np.float32))
        oa.zero_grad()
        ((a(x) - y) ** 2).mean().backward()
        oa.step()
        with ax.GradientTape() as tape:
            loss = ((b(x) - y) ** 2).mean()
        params = list(b.parameters())
        ob.apply_gradients(zip(tape.gradient(loss, params), params))
    for pa, pb in zip(a.parameters(), b.parameters()):
        np.testing.assert_allclose(pa.numpy(), pb.numpy(), rtol=1e-6, atol=1e-7)


def test_apply_gradients_leaves_grad_fields_and_other_params_alone():
    a, _ = _pair()
    opt = ax.optim.SGD(a.parameters(), lr=1.0)
    first, second = list(a.parameters())[:2]
    marker = ax.tensor(np.full(first.shape, 7.0, np.float32))
    first.grad = marker
    before = second.numpy().copy()
    g = ax.tensor(np.ones(first.shape, np.float32))
    old = first.numpy().copy()
    opt.apply_gradients([(g, first)])
    np.testing.assert_allclose(first.numpy(), old - 1.0)
    np.testing.assert_allclose(second.numpy(), before)  # no gradient given: untouched
    assert first.grad is marker  # .grad restored
    with pytest.raises(ValueError):
        opt.apply_gradients([(g, nn.Parameter(np.zeros(3, np.float32)))])  # not managed by this optimizer
    with pytest.raises(ValueError):
        opt.apply_gradients([(ax.tensor(np.ones(2, np.float32)), first)])  # shape mismatch
