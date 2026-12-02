"""nn.Module machinery and layers."""

import copy

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.autograd import gradcheck


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.bn = nn.BatchNorm1d(8)
        self.drop = nn.Dropout(0.5)
        self.fc2 = nn.Linear(8, 3)
        self.register_buffer("steps", ax.zeros(1))
        self.register_buffer("cache", ax.zeros(2), persistent=False)

    def forward(self, x):
        return self.fc2(self.drop(ax.relu(self.bn(self.fc1(x)))))


def test_registration_and_traversal():
    net = Net()
    names = [n for n, _ in net.named_parameters()]
    assert names == ["fc1.weight", "fc1.bias", "bn.weight", "bn.bias", "fc2.weight", "fc2.bias"]
    sd = net.state_dict()
    assert "steps" in sd and "cache" not in sd and "bn.running_mean" in sd and "bn.num_batches_tracked" in sd
    assert net.num_parameters() == 4 * 8 + 8 + 8 + 8 + 8 * 3 + 3
    assert [n for n, _ in net.named_modules()] == ["", "fc1", "bn", "drop", "fc2"]
    assert "fc1" in repr(net) and "Linear(in_features=4" in repr(net)


def test_state_dict_roundtrip_and_strict_errors():
    a, b = Net(), Net()
    b.load_state_dict(a.state_dict())
    x = ax.randn(5, 4)
    a.eval(), b.eval()
    np.testing.assert_allclose(a(x).numpy(), b(x).numpy())
    sd = a.state_dict()
    sd.pop("fc1.bias")
    with pytest.raises(RuntimeError, match="Missing key"):
        b.load_state_dict(sd)
    res = b.load_state_dict(sd, strict=False)
    assert res.missing_keys == ["fc1.bias"]
    bad = a.state_dict()
    bad["fc1.weight"] = ax.zeros(3, 3)
    with pytest.raises(RuntimeError, match="size mismatch"):
        b.load_state_dict(bad)


def test_train_eval_dropout_and_batchnorm():
    net = Net()
    x = ax.randn(16, 4)
    net.train()
    out1 = net(x)
    assert net.bn.num_batches_tracked.item() == 1
    assert not np.allclose(net.bn.running_mean.numpy(), 0)
    net.eval()
    e1, e2 = net(x).numpy(), net(x).numpy()
    np.testing.assert_array_equal(e1, e2)
    assert out1.shape == (16, 3)


def test_batchnorm_matches_formula():
    bn = nn.BatchNorm2d(3)
    x = ax.randn(4, 3, 5, 5) * 3 + 2
    y = bn(x).numpy()
    xn = x.numpy()
    mu = xn.mean((0, 2, 3), keepdims=True)
    var = xn.var((0, 2, 3), keepdims=True)
    np.testing.assert_allclose(y, (xn - mu) / np.sqrt(var + 1e-5), atol=1e-4)
    n = 4 * 25
    np.testing.assert_allclose(bn.running_var.numpy(), 0.9 + 0.1 * var.ravel() * n / (n - 1), rtol=1e-4)


def test_deepcopy_module_is_independent():
    net = Net()
    clone = copy.deepcopy(net)
    clone.fc1.weight.data[...] = 0
    assert not np.allclose(net.fc1.weight.numpy(), 0)


def test_freeze_and_zero_grad():
    net = Net()
    net.fc1.freeze()
    out = net(ax.randn(4, 4)).sum()
    out.backward()
    assert net.fc1.weight.grad is None
    assert net.fc2.weight.grad is not None
    net.zero_grad()
    assert net.fc2.weight.grad is None


def test_forward_hooks():
    lin = nn.Linear(2, 2)
    seen = []
    h = lin.register_forward_hook(lambda m, inp, out: seen.append(out.shape))
    lin(ax.ones(3, 2))
    h.remove()
    lin(ax.ones(3, 2))
    assert seen == [(3, 2)]


def test_sequential_and_containers():
    seq = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    assert seq(ax.ones(5, 3)).shape == (5, 2)
    assert isinstance(seq[1], nn.ReLU) and len(seq[:2]) == 2
    ml = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])
    assert len(list(ml.parameters())) == 6
    md = nn.ModuleDict({"a": nn.Linear(2, 2)})
    assert "a" in md and len(list(md.parameters())) == 2
    pl = nn.ParameterList([ax.zeros(2), ax.ones(3)])
    assert len(list(pl.parameters())) == 2


def test_module_to_dtype():
    net = nn.Linear(3, 2).to(ax.float64)
    assert net.weight.dtype == np.float64
    assert net(ax.ones(1, 3, dtype=ax.float64)).dtype == np.float64


@pytest.mark.parametrize("layer,shape,out", [
    (nn.Conv2d(3, 8, 3, padding=1), (2, 3, 8, 8), (2, 8, 8, 8)),
    (nn.Conv2d(4, 8, 3, stride=2, groups=2), (2, 4, 9, 9), (2, 8, 4, 4)),
    (nn.Conv2d(3, 4, 3, padding="same", padding_mode="reflect"), (1, 3, 6, 6), (1, 4, 6, 6)),
    (nn.Conv1d(3, 5, 3, padding=1), (2, 3, 10), (2, 5, 10)),
    (nn.ConvTranspose2d(4, 2, 4, stride=2, padding=1), (1, 4, 5, 5), (1, 2, 10, 10)),
    (nn.ConvTranspose1d(4, 2, 3, stride=2), (1, 4, 5), (1, 2, 11)),
    (nn.MaxPool2d(2), (1, 2, 8, 8), (1, 2, 4, 4)),
    (nn.AvgPool2d(3, 1, 1), (1, 2, 8, 8), (1, 2, 8, 8)),
    (nn.AdaptiveAvgPool2d((1, 1)), (2, 3, 7, 5), (2, 3, 1, 1)),
    (nn.AdaptiveAvgPool2d((3, 2)), (2, 3, 7, 5), (2, 3, 3, 2)),
    (nn.Upsample(scale_factor=2), (1, 2, 3, 3), (1, 2, 6, 6)),
    (nn.Upsample(scale_factor=2, mode="bilinear"), (1, 2, 3, 3), (1, 2, 6, 6)),
    (nn.PixelShuffle(2), (1, 8, 3, 3), (1, 2, 6, 6)),
    (nn.GroupNorm(2, 4), (2, 4, 3, 3), (2, 4, 3, 3)),
    (nn.LayerNorm(6), (2, 5, 6), (2, 5, 6)),
    (nn.RMSNorm(6), (2, 5, 6), (2, 5, 6)),
    (nn.Flatten(), (2, 3, 4), (2, 12)),
    (nn.GlobalAvgPool2d(), (2, 3, 4, 4), (2, 3)),
    (nn.PReLU(), (3, 4), (3, 4)),
    (nn.GELU(), (3, 4), (3, 4)),
    (nn.Softmax(dim=-1), (3, 4), (3, 4)),
])
def test_layer_shapes(layer, shape, out):
    x = ax.randn(*shape, requires_grad=True)
    y = layer(x)
    assert y.shape == out
    y.sum().backward()
    assert x.grad.shape == x.shape


def test_embedding_padding_idx():
    emb = nn.Embedding(10, 4, padding_idx=0)
    ids = ax.tensor([[0, 3, 0], [5, 0, 1]])
    out = emb(ids)
    assert out.shape == (2, 3, 4)
    np.testing.assert_array_equal(out.numpy()[0, 0], 0)
    out.sum().backward()
    np.testing.assert_array_equal(emb.weight.grad.numpy()[0], 0)
    assert emb.weight.grad.numpy()[3].sum() == 4


def test_lstm_matches_manual_cell():
    ax.manual_seed(0)
    lstm = nn.LSTM(3, 5, batch_first=True)
    cell = nn.LSTMCell(3, 5)
    cell.load_state_dict({"weight_ih": lstm.weight_ih_l0, "weight_hh": lstm.weight_hh_l0,
                          "bias_ih": lstm.bias_ih_l0, "bias_hh": lstm.bias_hh_l0})
    x = ax.randn(2, 4, 3)
    out, (h, c) = lstm(x)
    hh = cc = None
    for t in range(4):
        hh, cc = cell(x[:, t], None if hh is None else (hh, cc))
    np.testing.assert_allclose(out.numpy()[:, -1], hh.numpy(), atol=1e-6)
    np.testing.assert_allclose(h.numpy()[0], hh.numpy(), atol=1e-6)
    np.testing.assert_allclose(c.numpy()[0], cc.numpy(), atol=1e-6)


@pytest.mark.parametrize("cls", [nn.RNN, nn.LSTM, nn.GRU])
def test_rnn_shapes_bidirectional_multilayer(cls):
    m = cls(4, 6, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
    x = ax.randn(3, 5, 4)
    out, state = m(x)
    assert out.shape == (3, 5, 12)
    h = state[0] if cls is nn.LSTM else state
    assert h.shape == (4, 3, 6)
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters())
    unb, _ = cls(4, 6)(ax.randn(5, 4))
    assert unb.shape == (5, 6)


def test_rnn_gradcheck_float64():
    ax.set_default_dtype(ax.float64)
    try:
        gru = nn.GRU(2, 3, batch_first=True)
        x = ax.randn(2, 3, 2, requires_grad=True)
        gradcheck(lambda t: gru(t)[0], [x], atol=1e-5)
    finally:
        ax.set_default_dtype(ax.float32)


def test_multihead_attention_matches_reference():
    ax.manual_seed(1)
    mha = nn.MultiheadAttention(8, 2, batch_first=True)
    x = ax.randn(2, 5, 8)
    out, w = mha(x, x, x)
    W = mha.in_proj_weight.numpy()
    b = mha.in_proj_bias.numpy()
    xn = x.numpy()
    q, k, v = (xn @ W[i * 8:(i + 1) * 8].T + b[i * 8:(i + 1) * 8] for i in range(3))
    split = lambda t: t.reshape(2, 5, 2, 4).transpose(0, 2, 1, 3)
    q, k, v = split(q), split(k), split(v)
    s = q @ k.transpose(0, 1, 3, 2) / 2.0
    a = np.exp(s - s.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    o = (a @ v).transpose(0, 2, 1, 3).reshape(2, 5, 8)
    o = o @ mha.out_proj.weight.numpy().T + mha.out_proj.bias.numpy()
    np.testing.assert_allclose(out.numpy(), o, atol=1e-5)
    np.testing.assert_allclose(w.numpy(), a.mean(1), atol=1e-6)


def test_attention_masks():
    mha = nn.MultiheadAttention(4, 1, batch_first=True)
    x = ax.randn(1, 3, 4)
    _, w = mha(x, x, x, is_causal=True)
    assert np.allclose(np.triu(w.numpy()[0], 1), 0)
    kpm = ax.tensor([[False, False, True]])
    _, w2 = mha(x, x, x, key_padding_mask=kpm)
    assert np.allclose(w2.numpy()[0, :, 2], 0)
    causal = nn.Transformer.generate_square_subsequent_mask(3)
    _, w3 = mha(x, x, x, attn_mask=causal)
    np.testing.assert_allclose(w3.numpy(), w.numpy(), atol=1e-6)


def test_transformer_encoder_decoder():
    enc_layer = nn.TransformerEncoderLayer(16, 4, 32, dropout=0.0, batch_first=True)
    enc = nn.TransformerEncoder(enc_layer, 2)
    x = ax.randn(2, 7, 16)
    y = enc(x, is_causal=True)
    assert y.shape == (2, 7, 16)
    # layers are independent copies
    assert enc.layers[0].linear1.weight is not enc.layers[1].linear1.weight
    model = nn.Transformer(16, 4, 1, 1, 32, dropout=0.0, batch_first=True)
    out = model(x, ax.randn(2, 4, 16), tgt_is_causal=True)
    assert out.shape == (2, 4, 16)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_causal_encoder_ignores_future():
    enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True,
                                                           norm_first=True), 2)
    enc.eval()
    x = ax.randn(1, 6, 8)
    full = enc(x, is_causal=True).numpy()
    x2 = x.numpy().copy()
    x2[0, 4:] = 99.0
    part = enc(ax.tensor(x2), is_causal=True).numpy()
    np.testing.assert_allclose(full[0, :4], part[0, :4], atol=1e-5)


def test_loss_modules():
    logits = ax.randn(4, 3, requires_grad=True)
    y = ax.tensor([0, 1, 2, 1])
    loss = nn.CrossEntropyLoss(label_smoothing=0.1)(logits, y)
    loss.backward()
    assert logits.grad.shape == (4, 3)
    assert nn.MSELoss()(ax.ones(3), ax.zeros(3)).item() == 1.0
    assert nn.L1Loss(reduction="sum")(ax.ones(3), ax.zeros(3)).item() == 3.0
    assert nn.BCEWithLogitsLoss()(ax.zeros(2), ax.ones(2)).item() == pytest.approx(np.log(2), rel=1e-6)
    p = ax.tensor([0.9, 0.1])
    assert nn.BCELoss()(p, ax.tensor([1.0, 0.0])).item() == pytest.approx(-np.log(0.9), rel=1e-5)
    assert nn.FocalLoss()(ax.zeros(3), ax.ones(3)).item() > 0


def test_clip_grad_norm():
    w = ax.Parameter(ax.ones(4))
    (w * 10).sum().backward()
    norm = nn.utils.clip_grad_norm_([w], 1.0)
    assert norm.item() == pytest.approx(20.0)
    assert np.linalg.norm(w.grad.numpy()) == pytest.approx(1.0, rel=1e-4)


def test_functional_call_with_grad():
    lin = nn.Linear(3, 1)
    params = {k: v for k, v in lin.named_parameters()}
    x = ax.randn(5, 3)

    def loss(p):
        return ax.func.functional_call(lin, p, (x,)).sum()

    g = ax.grad(loss)(params)
    np.testing.assert_allclose(g["weight"].numpy(), x.numpy().sum(0, keepdims=True), rtol=1e-5)
    assert lin.weight.grad is None  # module untouched


def test_mlp_learns_xor():
    ax.manual_seed(0)
    X = ax.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=ax.float32)
    Y = ax.tensor([0, 1, 1, 0])
    model = nn.MLP(2, [16], 2, activation="tanh")
    opt = ax.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(300):
        loss = F.cross_entropy(model(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert model(X).argmax(-1).tolist() == [0, 1, 1, 0]
