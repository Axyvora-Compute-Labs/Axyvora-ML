"""Dropout: one pre-scaled random mask op (``RandomDropoutMask``) times the input."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn.functional as F
from axyvora import nn
from axyvora.jit.tracer import RANDOM_OPS


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16])
def test_kept_entries_are_scaled_exactly_and_the_rate_is_right(dtype):
    ax.manual_seed(0)
    x = np.random.default_rng(0).uniform(0.5, 2.0, (400, 500)).astype(dtype)
    p = 0.3
    out = F.dropout(ax.tensor(x), p).numpy()
    assert out.dtype == dtype
    kept = out != 0
    assert abs(kept.mean() - (1 - p)) < 0.005  # 200,000 draws: the standard error is 0.001
    want = x * dtype(1.0 / (1.0 - p))  # what x * mask * (1 / (1 - p)) gives for a kept entry
    np.testing.assert_array_equal(out[kept], want[kept])


@pytest.mark.parametrize("p", [0.001, 0.01, 0.1, 0.5, 0.99, 0.995])  # both ways of drawing the mask
def test_the_drop_rate_matches_p(p):
    ax.manual_seed(5)
    n = 400 * 500
    dropped = (F.dropout(ax.ones(400, 500), p).numpy() == 0).mean()
    assert abs(dropped - p) < 5 * np.sqrt(p * (1 - p) / n) + 2.0 ** -17  # 5 standard errors + threshold rounding


def test_the_gradient_is_the_mask_of_the_same_call():
    ax.manual_seed(1)
    x = ax.tensor(np.random.default_rng(1).uniform(0.5, 2.0, (64, 32)).astype(np.float32), requires_grad=True)
    out = F.dropout(x, 0.5)
    out.sum().backward()
    g = x.grad.numpy()
    np.testing.assert_array_equal(np.unique(g), np.array([0.0, 2.0], np.float32))
    np.testing.assert_array_equal(x.numpy() * g, out.numpy())  # zero exactly where the output was dropped


def test_keys_make_masks_reproducible():
    x = ax.ones(32, 32)
    k1, k2 = ax.random.split(ax.random.key(3))
    a, b = F.dropout(x, 0.5, key=k1).numpy(), F.dropout(x, 0.5, key=k1).numpy()
    c = F.dropout(x, 0.5, key=k2).numpy()
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_integer_inputs_keep_the_zero_one_mask_path():
    x = ax.tensor(np.full((50, 50), 4, np.int64))
    out = F.dropout(x, 0.5).numpy()
    assert set(np.unique(out)) <= {0.0, 8.0}


def test_dropout2d_drops_whole_channels_with_the_scale():
    ax.manual_seed(2)
    out = F.dropout2d(ax.ones(8, 16, 5, 5), 0.25).numpy()
    per_channel = out.reshape(8, 16, -1)
    assert np.all(per_channel.min(-1) == per_channel.max(-1))  # each channel all kept or all dropped
    assert set(np.unique(out)) <= {0.0, np.float32(1 / 0.75)}


def test_eval_mode_and_p_zero_are_the_identity():
    x = ax.randn(4, 5)
    assert F.dropout(x, 0.0) is x and F.dropout(x, 0.5, training=False) is x
    m = nn.Dropout(0.5).eval()
    np.testing.assert_array_equal(m(x).numpy(), x.numpy())


def test_the_mask_op_is_random_for_jit_and_exporters():
    assert "RandomDropoutMask" in RANDOM_OPS


def test_jit_redraws_the_mask_and_its_gradient_on_every_call():
    # A mask kept outside the traced graph would be replayed as a constant: forward and backward of
    # later calls would disagree with each other or repeat the first call's mask.
    def step(x):
        return ax.func.value_and_grad(lambda v: F.dropout(v, 0.5).sum())(x)

    jstep = ax.jit(step)
    x = ax.tensor(np.random.default_rng(4).uniform(0.5, 2.0, (32, 16)).astype(np.float32))
    seen = []
    for _ in range(3):
        value, g = jstep(x)
        g = g.numpy()
        np.testing.assert_allclose(value.numpy(), (x.numpy() * g).sum(), rtol=1e-5)  # same mask both ways
        seen.append(g)
    assert not np.array_equal(seen[0], seen[1]) and not np.array_equal(seen[1], seen[2])
