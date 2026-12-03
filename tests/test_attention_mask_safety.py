"""Additive attention masks that hold the dtype's minimum must not overflow into NaN."""

import warnings

import numpy as np

import axyvora as ax
import axyvora.nn.functional as F


def test_additive_min_mask_stays_finite_and_matches_boolean_mask():
    rng = np.random.default_rng(0)
    q, k, v = (ax.tensor(rng.standard_normal((1, 2, 4, 8)).astype(np.float32)) for _ in range(3))
    keep = np.ones((4, 4), dtype=bool)
    keep[1] = False  # a fully masked row
    keep[2, :2] = False
    additive = np.where(keep, 0.0, np.finfo(np.float32).min).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no overflow warning
        out_add = F.scaled_dot_product_attention(q, k, v, attn_mask=ax.tensor(additive)).numpy()
    out_bool = F.scaled_dot_product_attention(q, k, v, attn_mask=ax.tensor(keep)).numpy()
    assert np.isfinite(out_add).all()
    np.testing.assert_allclose(out_add, out_bool, rtol=1e-5, atol=1e-6)
