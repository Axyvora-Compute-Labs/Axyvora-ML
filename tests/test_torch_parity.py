"""Numerical parity with PyTorch (skipped when torch is not installed).

Weights are copied from PyTorch modules with ``load_state_dict`` — which also
verifies that parameter names/layouts are PyTorch compatible — and forward
outputs, input gradients and parameter gradients are compared.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import axyvora as ax  # noqa: E402
import axyvora.nn as nn  # noqa: E402
import axyvora.nn.functional as F  # noqa: E402

torch.manual_seed(0)


@pytest.fixture(autouse=True)
def _float64():
    ax.set_default_dtype(ax.float64)
    torch.set_default_dtype(torch.float64)
    yield
    ax.set_default_dtype(ax.float32)
    torch.set_default_dtype(torch.float32)


def copy_weights(tm, am):
    sd = {k: v.detach().numpy() for k, v in tm.state_dict().items()}
    am.load_state_dict(sd, strict=True)


def run_both(tm, am, *inputs, out_index=None, train=False):
    tm.train(train)
    am.train(train)
    t_in = [torch.tensor(x, requires_grad=x.dtype.kind == "f") for x in inputs]
    a_in = [ax.tensor(x, requires_grad=x.dtype.kind == "f") for x in inputs]
    t_out = tm(*t_in)
    a_out = am(*a_in)
    if out_index is not None:
        t_out, a_out = t_out[out_index], a_out[out_index]
    np.testing.assert_allclose(a_out.numpy(), t_out.detach().numpy(), rtol=1e-6, atol=1e-7)
    cot = np.random.default_rng(1).standard_normal(t_out.shape)
    (t_out * torch.tensor(cot)).sum().backward()
    (a_out * ax.tensor(cot)).sum().backward()
    for t, a in zip(t_in, a_in):
        if t.requires_grad:
            np.testing.assert_allclose(a.grad.numpy(), t.grad.numpy(), rtol=1e-5, atol=1e-7)
    tp = dict(tm.named_parameters())
    for name, p in am.named_parameters():
        np.testing.assert_allclose(p.grad.numpy(), tp[name].grad.numpy(), rtol=1e-5, atol=1e-7, err_msg=name)


rng = np.random.default_rng(0)


@pytest.mark.parametrize("kw", [dict(), dict(stride=2, padding=1), dict(padding=2, dilation=2),
                                dict(stride=2, groups=2), dict(padding="same")])
def test_conv2d(kw):
    tm = torch.nn.Conv2d(4, 6, 3, **kw)
    am = nn.Conv2d(4, 6, 3, **kw)
    copy_weights(tm, am)
    run_both(tm, am, rng.standard_normal((2, 4, 9, 8)))


@pytest.mark.parametrize("kw", [dict(), dict(stride=2, padding=1, output_padding=1), dict(stride=3, groups=2)])
def test_conv_transpose2d(kw):
    tm = torch.nn.ConvTranspose2d(4, 6, 3, **kw)
    am = nn.ConvTranspose2d(4, 6, 3, **kw)
    copy_weights(tm, am)
    run_both(tm, am, rng.standard_normal((2, 4, 5, 6)))


def test_conv1d_and_pools():
    tm, am = torch.nn.Conv1d(3, 5, 4, stride=2, padding=1), nn.Conv1d(3, 5, 4, stride=2, padding=1)
    copy_weights(tm, am)
    run_both(tm, am, rng.standard_normal((2, 3, 11)))
    x = rng.permutation(2 * 3 * 7 * 7).reshape(2, 3, 7, 7).astype(np.float64)
    for tm, am in [(torch.nn.MaxPool2d(3, 2, 1), nn.MaxPool2d(3, 2, 1)), (torch.nn.AvgPool2d(2), nn.AvgPool2d(2)),
                   (torch.nn.AdaptiveAvgPool2d((3, 2)), nn.AdaptiveAvgPool2d((3, 2)))]:
        run_both(tm, am, x)


@pytest.mark.parametrize("train", [True, False])
def test_batchnorm2d(train):
    tm, am = torch.nn.BatchNorm2d(3), nn.BatchNorm2d(3)
    with torch.no_grad():
        tm.weight.uniform_(0.5, 1.5)
        tm.bias.uniform_(-0.5, 0.5)
        tm.running_mean.uniform_(-1, 1)
        tm.running_var.uniform_(0.5, 2)
    copy_weights(tm, am)
    run_both(tm, am, rng.standard_normal((4, 3, 5, 5)) * 2 + 1, train=train)
    np.testing.assert_allclose(am.running_mean.numpy(), tm.running_mean.numpy(), rtol=1e-6)
    np.testing.assert_allclose(am.running_var.numpy(), tm.running_var.numpy(), rtol=1e-6)


def test_norms_and_embedding():
    for tm, am, shape in [(torch.nn.LayerNorm(6), nn.LayerNorm(6), (3, 4, 6)),
                          (torch.nn.GroupNorm(2, 4), nn.GroupNorm(2, 4), (2, 4, 3, 3)),
                          (torch.nn.RMSNorm(6, eps=1e-6), nn.RMSNorm(6, eps=1e-6), (3, 6))]:
        with torch.no_grad():
            for p in tm.parameters():
                p.uniform_(0.5, 1.5)
        copy_weights(tm, am)
        run_both(tm, am, rng.standard_normal(shape))
    te, ae = torch.nn.Embedding(10, 4, padding_idx=0), nn.Embedding(10, 4, padding_idx=0)
    copy_weights(te, ae)
    ids = np.array([[0, 3, 3], [9, 0, 1]])
    np.testing.assert_allclose(ae(ax.tensor(ids)).numpy(), te(torch.tensor(ids)).detach().numpy())
    te(torch.tensor(ids)).sum().backward()
    ae(ax.tensor(ids)).sum().backward()
    np.testing.assert_allclose(ae.weight.grad.numpy(), te.weight.grad.numpy())


@pytest.mark.parametrize("cls", ["RNN", "LSTM", "GRU"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_recurrent(cls, bidirectional):
    tm = getattr(torch.nn, cls)(3, 5, num_layers=2, batch_first=True, bidirectional=bidirectional)
    am = getattr(nn, cls)(3, 5, num_layers=2, batch_first=True, bidirectional=bidirectional)
    copy_weights(tm, am)
    run_both(tm, am, rng.standard_normal((2, 4, 3)), out_index=0)


def test_recurrent_final_states():
    tm, am = torch.nn.LSTM(3, 4, num_layers=2), nn.LSTM(3, 4, num_layers=2)
    copy_weights(tm, am)
    x = rng.standard_normal((5, 2, 3))
    _, (th, tc) = tm(torch.tensor(x))
    _, (ah, ac) = am(ax.tensor(x))
    np.testing.assert_allclose(ah.numpy(), th.detach().numpy(), rtol=1e-6)
    np.testing.assert_allclose(ac.numpy(), tc.detach().numpy(), rtol=1e-6)


@pytest.mark.parametrize("batch_first", [False, True])
def test_multihead_attention_masks(batch_first):
    tm = torch.nn.MultiheadAttention(8, 2, batch_first=batch_first)
    am = nn.MultiheadAttention(8, 2, batch_first=batch_first)
    copy_weights(tm, am)
    shape = (2, 5, 8) if batch_first else (5, 2, 8)
    x = rng.standard_normal(shape)
    kpm = np.array([[False] * 5, [False, False, False, True, True]])
    causal = np.triu(np.ones((5, 5), dtype=bool), 1)
    to, tw = tm(*(torch.tensor(x),) * 3, key_padding_mask=torch.tensor(kpm), attn_mask=torch.tensor(causal))
    xa = ax.tensor(x)
    ao, aw = am(xa, xa, xa, key_padding_mask=ax.tensor(kpm), attn_mask=ax.tensor(causal))
    np.testing.assert_allclose(ao.numpy(), to.detach().numpy(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(aw.numpy(), tw.detach().numpy(), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("norm_first", [False, True])
@pytest.mark.parametrize("activation", ["relu", "gelu"])
def test_transformer_layers(norm_first, activation):
    kw = dict(dim_feedforward=16, dropout=0.0, batch_first=True, norm_first=norm_first, activation=activation)
    tm, am = torch.nn.TransformerEncoderLayer(8, 2, **kw), nn.TransformerEncoderLayer(8, 2, **kw)
    copy_weights(tm, am)
    run_both(tm, am, rng.standard_normal((2, 5, 8)))
    td, ad = torch.nn.TransformerDecoderLayer(8, 2, **kw), nn.TransformerDecoderLayer(8, 2, **kw)
    copy_weights(td, ad)
    run_both(td, ad, rng.standard_normal((2, 4, 8)), rng.standard_normal((2, 6, 8)))


def test_full_transformer_state_dict_compat():
    kw = dict(d_model=8, nhead=2, num_encoder_layers=2, num_decoder_layers=1, dim_feedforward=16, dropout=0.0,
              batch_first=True)
    tm, am = torch.nn.Transformer(**kw), nn.Transformer(**kw)
    copy_weights(tm, am)
    src, tgt = rng.standard_normal((2, 6, 8)), rng.standard_normal((2, 3, 8))
    mask = tm.generate_square_subsequent_mask(3)
    to = tm(torch.tensor(src), torch.tensor(tgt), tgt_mask=mask)
    ao = am(ax.tensor(src), ax.tensor(tgt), tgt_mask=nn.Transformer.generate_square_subsequent_mask(3))
    np.testing.assert_allclose(ao.numpy(), to.detach().numpy(), rtol=1e-6, atol=1e-8)


def test_losses():
    z = rng.standard_normal((6, 4))
    y = np.array([0, 3, 1, -100, 2, 3])
    w = np.array([1.0, 2.0, 0.5, 1.5])
    tz, az = torch.tensor(z, requires_grad=True), ax.tensor(z, requires_grad=True)
    cases = [
        (lambda a: F.cross_entropy(a, ax.tensor(y), weight=ax.tensor(w), label_smoothing=0.1),
         lambda t: torch.nn.functional.cross_entropy(t, torch.tensor(y), weight=torch.tensor(w),
                                                     label_smoothing=0.1)),
        (lambda a: F.binary_cross_entropy_with_logits(a, ax.tensor((z > 0).astype(float)), pos_weight=ax.tensor(w)),
         lambda t: torch.nn.functional.binary_cross_entropy_with_logits(
             t, torch.tensor((z > 0).astype(float)), pos_weight=torch.tensor(w))),
        (lambda a: F.smooth_l1_loss(a, ax.tensor(z * 0.3), beta=0.5),
         lambda t: torch.nn.functional.smooth_l1_loss(t, torch.tensor(z * 0.3), beta=0.5)),
        (lambda a: F.huber_loss(a, ax.tensor(z * 0.3), delta=0.7),
         lambda t: torch.nn.functional.huber_loss(t, torch.tensor(z * 0.3), delta=0.7)),
        (lambda a: F.kl_div(F.log_softmax(a, -1), ax.softmax(ax.tensor(z[::-1].copy()), -1), reduction="batchmean"),
         lambda t: torch.nn.functional.kl_div(torch.log_softmax(t, -1), torch.softmax(torch.tensor(z[::-1].copy()), -1),
                                              reduction="batchmean")),
    ]
    for af, tf in cases:
        tz.grad, az.grad = None, None
        tl, al = tf(tz), af(az)
        assert np.isclose(al.item(), tl.item(), rtol=1e-7)
        tl.backward()
        al.backward()
        np.testing.assert_allclose(az.grad.numpy(), tz.grad.numpy(), rtol=1e-6, atol=1e-10)
    seq = rng.standard_normal((2, 5, 7))
    tgt = rng.integers(0, 5, size=(2, 7))
    np.testing.assert_allclose(F.cross_entropy(ax.tensor(seq), ax.tensor(tgt)).item(),
                               torch.nn.functional.cross_entropy(torch.tensor(seq), torch.tensor(tgt)).item())


def test_activations():
    x = rng.standard_normal((5, 4)) * 3
    pairs = [(F.gelu, torch.nn.functional.gelu), (lambda v: F.gelu(v, "tanh"),
                                                  lambda v: torch.nn.functional.gelu(v, approximate="tanh")),
             (F.silu, torch.nn.functional.silu), (F.mish, torch.nn.functional.mish), (F.elu, torch.nn.functional.elu),
             (F.selu, torch.nn.functional.selu), (F.softplus, torch.nn.functional.softplus),
             (F.logsigmoid, torch.nn.functional.logsigmoid), (F.hardswish, torch.nn.functional.hardswish)]
    for af, tf in pairs:
        np.testing.assert_allclose(af(ax.tensor(x)).numpy(), tf(torch.tensor(x)).numpy(), rtol=1e-6, atol=2e-7)


OPTS = [("SGD", dict(lr=0.1, momentum=0.9, nesterov=True, weight_decay=0.01)),
        ("Adam", dict(lr=0.01, amsgrad=True, weight_decay=0.01)), ("AdamW", dict(lr=0.01)),
        ("RMSprop", dict(lr=0.01, momentum=0.5, centered=True)), ("Adagrad", dict(lr=0.1, lr_decay=0.01)),
        ("Adadelta", dict(lr=1.0)), ("Adamax", dict(lr=0.01)), ("NAdam", dict(lr=0.01)), ("RAdam", dict(lr=0.01))]


@pytest.mark.parametrize("name,kw", OPTS, ids=[o[0] for o in OPTS])
def test_optimizer_trajectories(name, kw):
    w0 = rng.standard_normal(5)
    A = rng.standard_normal((8, 5))
    tw = torch.tensor(w0, requires_grad=True)
    aw = ax.Parameter(w0.copy())
    to = getattr(torch.optim, name)([tw], **kw)
    ao = getattr(ax.optim, name)([aw], **kw)
    for _ in range(12):
        to.zero_grad()
        ao.zero_grad()
        (torch.tanh(torch.tensor(A) @ tw) ** 2).sum().backward()
        (ax.tanh(ax.tensor(A) @ aw) ** 2).sum().backward()
        to.step()
        ao.step()
    np.testing.assert_allclose(aw.numpy(), tw.detach().numpy(), rtol=1e-7, atol=1e-10)


def test_lr_schedulers():
    def lrs(tsched, asched, n=20):
        tp = torch.nn.Parameter(torch.zeros(1))
        ap = ax.Parameter(np.zeros(1))
        to = torch.optim.SGD([tp], lr=0.5)
        ao = ax.optim.SGD([ap], lr=0.5)
        ts, as_ = tsched(to), asched(ao)
        out = []
        for _ in range(n):
            out.append((to.param_groups[0]["lr"], ao.param_groups[0]["lr"]))
            to.step()
            ts.step()
            as_.step()
        return np.array(out)

    S = ax.optim.lr_scheduler
    T = torch.optim.lr_scheduler
    for tsched, asched in [
        (lambda o: T.StepLR(o, 3, 0.5), lambda o: S.StepLR(o, 3, 0.5)),
        (lambda o: T.MultiStepLR(o, [2, 5], 0.1), lambda o: S.MultiStepLR(o, [2, 5], 0.1)),
        (lambda o: T.ExponentialLR(o, 0.9), lambda o: S.ExponentialLR(o, 0.9)),
        (lambda o: T.CosineAnnealingLR(o, 10, 0.01), lambda o: S.CosineAnnealingLR(o, 10, 0.01)),
        (lambda o: T.LinearLR(o, 0.2, 1.0, 5), lambda o: S.LinearLR(o, 0.2, 1.0, 5)),
        (lambda o: T.OneCycleLR(o, max_lr=1.0, total_steps=21), lambda o: S.OneCycleLR(o, 1.0, 21)),
        (lambda o: T.PolynomialLR(o, 10, 2.0), lambda o: S.PolynomialLR(o, 10, 2.0)),
    ]:
        res = lrs(tsched, asched)
        np.testing.assert_allclose(res[:, 1], res[:, 0], rtol=1e-9, atol=1e-12)


def test_safetensors_written_by_axyvora_load_in_torch_layout(tmp_path):
    tm = torch.nn.Linear(4, 3)
    am = nn.Linear(4, 3)
    copy_weights(tm, am)
    path = str(tmp_path / "m.safetensors")
    ax.save_safetensors(am.state_dict(), path)
    back = ax.load_safetensors(path)
    np.testing.assert_array_equal(back["weight"].numpy(), tm.weight.detach().numpy())
