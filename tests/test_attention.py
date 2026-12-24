"""Fused attention primitive: values and gradients vs. PyTorch and finite differences."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.autograd import gradcheck, gradgradcheck
from axyvora.ops import attention as attn_mod

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="needs PyTorch (reference implementation)")

RNG = np.random.default_rng(0)


def r(*s, dtype=np.float32):
    return RNG.standard_normal(s).astype(dtype)


def _torch_sdpa(q, k, v, mask=None, scale=None):
    tq, tk, tv = (torch.tensor(a, requires_grad=True) for a in (q, k, v))
    hq, hk = q.shape[-3], k.shape[-3]
    kk, vv = tk, tv
    if hq != hk:
        kk = tk.repeat_interleave(hq // hk, dim=-3)
        vv = tv.repeat_interleave(hq // hk, dim=-3)
    m = None if mask is None else torch.tensor(mask)
    out = torch.nn.functional.scaled_dot_product_attention(tq, kk, vv, attn_mask=m, scale=scale)
    return out, (tq, tk, tv)


def _causal(lq, lk):
    return np.tril(np.ones((lq, lk), dtype=bool), lk - lq)


@needs_torch
@pytest.mark.parametrize("hq,hk,lq,lk,causal,mask_kind", [
    (4, 4, 5, 5, False, None), (4, 4, 5, 5, True, None), (4, 2, 3, 7, True, None), (6, 1, 1, 9, True, None),
    (4, 4, 5, 6, False, "bool"), (4, 2, 5, 6, False, "float"), (4, 2, 4, 4, True, "float_heads"),
])
def test_forward_and_backward_match_torch(hq, hk, lq, lk, causal, mask_kind):
    q, k, v = r(2, hq, lq, 8), r(2, hk, lk, 8), r(2, hk, lk, 8)
    g = r(2, hq, lq, 8)
    mask = None
    if mask_kind == "bool":
        mask = RNG.random((2, 1, lq, lk)) > 0.3
        mask[..., 0] = True
    elif mask_kind == "float":
        mask = r(lq, lk)
    elif mask_kind == "float_heads":
        mask = r(1, hq, lq, lk)
    tmask = mask
    if causal:
        c = _causal(lq, lk)
        tmask = c if mask is None else (c & mask if mask.dtype == bool else np.where(c, mask, -np.inf))
    tout, (tq, tk, tv) = _torch_sdpa(q, k, v, tmask)
    tout.backward(torch.tensor(g))

    aq, ak, av = (ax.tensor(a, requires_grad=True) for a in (q, k, v))
    out = F.scaled_dot_product_attention(aq, ak, av, None if mask is None else ax.tensor(mask), is_causal=causal)
    out.backward(ax.tensor(g))
    np.testing.assert_allclose(out.numpy(), tout.detach().numpy(), rtol=1e-5, atol=1e-5)
    for a, t in ((aq, tq), (ak, tk), (av, tv)):
        np.testing.assert_allclose(a.grad.numpy(), t.grad.numpy(), rtol=1e-4, atol=1e-5)


def test_blocked_forward_equals_unblocked(monkeypatch):
    q, k, v = r(2, 3, 33, 4), r(2, 3, 40, 4), r(2, 3, 40, 4)
    mask = r(33, 40)
    ref = attn_mod.attention_forward(q, k, v, mask, 0.5, True)
    monkeypatch.setattr(attn_mod, "_BLOCK_ELEMS", 7 * 40 * 6)  # 7 query rows per block
    np.testing.assert_allclose(attn_mod.attention_forward(q, k, v, mask, 0.5, True), ref, rtol=1e-6, atol=1e-6)


def test_gradcheck_including_float_mask_and_second_order():
    q, k, v = (ax.tensor(r(1, 4, 3, 2, dtype=np.float64), requires_grad=True) for _ in range(3))
    k = ax.tensor(r(1, 2, 3, 2, dtype=np.float64), requires_grad=True)
    v = ax.tensor(r(1, 2, 3, 2, dtype=np.float64), requires_grad=True)
    m = ax.tensor(r(3, 3, dtype=np.float64), requires_grad=True)

    def fn(q, k, v, m):
        return attn_mod.attention(q, k, v, m, scale=0.7, causal=True)

    assert gradcheck(fn, [q, k, v, m])
    assert gradgradcheck(lambda q, k, v: attn_mod.attention(q, k, v, scale=0.7, causal=True), [q, k, v])


@pytest.mark.parametrize("qs,ks,vs,ms", [
    ((1, 3), (5, 6), (5, 6), None), ((5, 3), (1, 6), (1, 6), None), ((5, 3), (1, 6), (5, 6), None),
    ((1, 3), (5, 6), (1, 6), None), ((2, 1, 3), (2, 5, 6), (2, 5, 6), None), ((3,), (5, 6), (5, 6), None),
    ((1, 3), (1, 6), (1, 6), (5, 3, 6)), ((5, 0), (5, 6), (5, 6), None), ((5, 3), (5, 0), (5, 0), None),
    ((0, 3), (0, 6), (0, 6), None),
])
def test_leading_axes_broadcast_like_matmul(qs, ks, vs, ms):
    """One set of learned queries for a batch (axis -3 is 1 against 5) was taken for grouped heads and raised."""
    q, k, v = (ax.tensor(r(*s, 4, dtype=np.float64), requires_grad=True) for s in (qs, ks, vs))
    mask = None if ms is None else ax.tensor(r(*ms, dtype=np.float64), requires_grad=True)
    inputs = [q, k, v] + ([] if mask is None else [mask])
    scores = (q @ k.swapaxes(-1, -2)) * 0.5
    want = F.softmax(scores if mask is None else scores + mask, axis=-1) @ v
    got = F.scaled_dot_product_attention(q, k, v, mask, scale=0.5)
    np.testing.assert_allclose(got.numpy(), want.numpy(), atol=1e-12)
    g = ax.tensor(r(*want.shape, dtype=np.float64))
    for a, b in zip(ax.autograd.grad((got * g).sum(), inputs), ax.autograd.grad((want * g).sum(), inputs)):
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-12)


def test_shape_errors():
    with pytest.raises(ValueError, match="multiple of key/value heads"):
        attn_mod.attention(ax.tensor(r(1, 3, 2, 4)), ax.tensor(r(1, 2, 2, 4)), ax.tensor(r(1, 2, 2, 4)))


def test_multihead_attention_fused_path_matches_composite():
    mha = nn.MultiheadAttention(8, 2, batch_first=True).eval()
    x = ax.tensor(r(3, 5, 8))
    kpm = np.zeros((3, 5), dtype=bool)
    kpm[0, -2:] = True
    causal = np.triu(np.ones((5, 5), dtype=bool), 1)
    with ax.no_grad():
        fused, _ = mha(x, x, x, key_padding_mask=ax.tensor(kpm), attn_mask=ax.tensor(causal), need_weights=False)
        ref, w = mha(x, x, x, key_padding_mask=ax.tensor(kpm), attn_mask=ax.tensor(causal), need_weights=True)
    np.testing.assert_allclose(fused.numpy(), ref.numpy(), rtol=1e-5, atol=1e-6)
    assert w is not None


def test_onnx_export_of_grouped_causal_attention():
    ort = pytest.importorskip("onnxruntime")

    def fn(q, k, v):
        return attn_mod.attention(q, k, v, scale=0.5, causal=True)

    q, k, v = r(1, 4, 3, 8), r(1, 2, 5, 8), r(1, 2, 5, 8)
    data = ax.onnx.export(fn, (q, k, v), dynamic_axes={0: {2: "lq"}, 1: {2: "lk"}, 2: {2: "lk"}})
    sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    for lq, lk in ((3, 5), (1, 9), (6, 6)):
        q, k, v = r(1, 4, lq, 8), r(1, 2, lk, 8), r(1, 2, lk, 8)
        ref = fn(ax.tensor(q), ax.tensor(k), ax.tensor(v)).numpy()
        got = sess.run(None, {"input_0": q, "input_1": k, "input_2": v})[0]
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
