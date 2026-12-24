"""Edge cases of the numeric core that real models hit: half precision, zero vectors, shared gradients, jit guards."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="needs PyTorch (reference implementation)")

RNG = np.random.default_rng(0)


def f32(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


# --------------------------------------------------------------------------- #
# half precision and zero vectors
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,fn", [
    ("layer_norm", lambda x: F.layer_norm(x, 6)), ("rms_norm", lambda x: F.rms_norm(x, 6)),
    ("group_norm", lambda x: F.group_norm(x, 2)), ("instance_norm", F.instance_norm),
    ("batch_norm", lambda x: F.batch_norm(x, None, None, training=True)), ("normalize", F.normalize),
    ("cosine", lambda x: F.cosine_similarity(x, x + 1, dim=-1)), ("std", lambda x: x.std(axis=-1)),
    ("norm", lambda x: x.norm()), ("norm3", lambda x: ax.linalg.norm(x, 3, axis=-1)),
])
def test_float16_statistics_do_not_overflow(name, fn):
    """The square of 256 is infinite in float16: every normalisation of such activations returned zeros."""
    x = (RNG.standard_normal((2, 4, 6)) * 400).astype(np.float16)
    got, want = fn(ax.tensor(x)), fn(ax.tensor(x.astype(np.float64)))
    assert got.dtype == np.float16
    np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=2e-3, atol=2e-3)
    t = ax.tensor(x, requires_grad=True)
    fn(t).sum().backward()
    assert np.isfinite(t.grad.numpy()).all() and t.grad.dtype == np.float16


def test_float16_softmax_over_many_classes():
    x = ax.zeros(70000, dtype=np.float16)  # the sum of exponentials is above the float16 range
    assert float(F.softmax(x, -1)[0].item()) == pytest.approx(1 / 70000, rel=1e-2)
    assert float(ax.logsumexp(x).item()) == pytest.approx(np.log(70000), rel=1e-3)
    tail = F.log_softmax(ax.tensor(np.array([0, -9.3], np.float16)), -1)
    assert tail.numpy()[0] == pytest.approx(-9.14e-5, rel=1e-2)  # 1 + 9e-5 is 1 in float16


@pytest.mark.parametrize("fn", [
    lambda x: x.norm(axis=-1), lambda x: ax.linalg.norm(x, 3, axis=-1), lambda x: x.std(axis=-1),
    lambda x: F.normalize(x, dim=-1), lambda x: F.cosine_similarity(x, ax.ones_like(x), dim=-1),
])
def test_zero_and_constant_rows_have_a_zero_gradient_not_nan(fn):
    x = ax.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 4.0], [2.0, 2.0, 2.0]], dtype=np.float64, requires_grad=True)
    (g,) = ax.autograd.grad(fn(x).sum(), x, create_graph=True)
    assert np.isfinite(g.numpy()).all()
    if fn(x).shape == (3,) and np.allclose(fn(x).numpy()[1], [5.0]):
        np.testing.assert_allclose(g.numpy()[:2], [[0, 0, 0], [0.6, 0, 0.8]])
    (h,) = ax.autograd.grad((g * g).sum(), x)
    assert np.isfinite(h.numpy()).all()


def test_exported_norm_keeps_the_sqrt_op():
    prog = ax.export(lambda x: x.norm(axis=-1) + x.std(axis=-1), f32(2, 3))
    assert prog.graph.op_counts().get("Sqrt") == 2
    x = f32(2, 3)
    np.testing.assert_allclose(ax.InferenceSession(prog).run(x), np.linalg.norm(x, axis=-1) + x.std(-1), rtol=1e-5)


def test_empty_inputs():
    assert F.softmax(ax.zeros((2, 0)), -1).shape == F.log_softmax(ax.zeros((2, 0)), -1).shape == (2, 0)
    assert F.group_norm(ax.zeros((0, 4, 3)), 2).shape == (0, 4, 3)
    assert F.linear(ax.zeros((2, 3, 0)), ax.zeros((5, 0))).shape == (2, 3, 5)
    with pytest.raises(ValueError, match="cannot be divided"):
        F.group_norm(ax.zeros((2, 5, 4)), 2)


@pytest.mark.parametrize("shape", [(), (1,), (3,), (1, 3)])
def test_linear_bias_of_any_broadcastable_shape_has_a_gradient_of_its_shape(shape):
    x, w = ax.tensor(f32(5, 4)), ax.tensor(f32(3, 4))
    b = ax.tensor(f32(*shape), requires_grad=True)
    F.linear(x, w, b).sum().backward()
    np.testing.assert_allclose(b.grad.numpy(), np.full(shape, 15 / max(b.numel(), 1), np.float32))
