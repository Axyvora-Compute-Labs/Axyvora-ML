"""nn.Input / nn.Model (Keras-style functional graphs) and weight/spectral normalisation."""

import copy
import pickle

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn

R = np.random.default_rng(0)


def _x(*shape):
    return ax.tensor(R.normal(size=shape).astype(np.float32))


def test_a_functional_mlp_is_an_ordinary_module():
    ax.manual_seed(0)
    inputs = nn.Input(shape=(8,), name="features")
    h = nn.ReLU()(nn.Linear(8, 16)(inputs))
    outputs = nn.Linear(16, 3)(h)
    model = nn.Model(inputs, outputs, name="mlp")
    assert inputs.shape == (None, 8) and outputs.shape == (None, 3)
    assert model.input_shape == (None, 8) and model.output_shape == (None, 3)
    seq = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    seq.load_state_dict({k.replace("layers.", ""): v for k, v in model.state_dict().items()})
    x = _x(5, 8)
    np.testing.assert_allclose(model(x).numpy(), seq(x).numpy(), rtol=1e-6)
    assert list(model.state_dict()) == ["layers.0.weight", "layers.0.bias", "layers.2.weight", "layers.2.bias"]
    text = model.summary(print_fn=None)
    assert "Model: mlp" in text and "Total params: 195" in text
    with pytest.raises(ValueError, match="expects shape"):
        model(_x(5, 7))


def test_branches_shared_layers_multiple_inputs_and_outputs():
    ax.manual_seed(1)
    a, b = nn.Input((4,), name="a"), nn.Input((6,), name="b")
    shared = nn.Linear(4, 4)
    merged = nn.Concatenate(axis=-1)([shared(a), shared(shared(a)), nn.Linear(6, 2)(b)])
    total = nn.Add()(merged[:, :4], -merged[:, 4:8] * 0.5)
    out = {"merged": merged, "total": total @ ax.tensor(np.eye(4, dtype=np.float32)) + 1.0}
    model = nn.Model({"a": a, "b": b}, out)
    assert model.output_shape == {"merged": (None, 10), "total": (None, 4)}
    xa, xb = _x(3, 4), _x(3, 6)
    res = model({"a": xa, "b": xb})
    same = model(a=xa, b=xb)
    np.testing.assert_allclose(res["total"].numpy(), same["total"].numpy())
    s1 = shared(xa)
    s2 = shared(s1)
    want = s1.numpy() - 0.5 * s2.numpy() + 1.0
    np.testing.assert_allclose(res["total"].numpy(), want, rtol=1e-5, atol=1e-6)
    assert sum(1 for m in model.layers if m is shared) == 1  # shared layer registered once
    with pytest.raises(KeyError, match="missing"):
        model({"a": xa})
    with pytest.raises(TypeError):
        model(xa, xb)


def test_nested_models_lambda_and_training():
    ax.manual_seed(2)
    inner_in = nn.Input((5,))
    encoder = nn.Model(inner_in, nn.Tanh()(nn.Linear(5, 3)(inner_in)))
    x_in = nn.Input((5,))
    z = encoder(x_in)
    out = nn.Lambda(lambda t: t * 2.0)(nn.Linear(3, 1)(z))
    model = nn.Model(x_in, out)
    opt = ax.optim.Adam(model.parameters(), lr=0.05)
    x = _x(64, 5)
    y = ax.tensor((x.numpy()[:, :1] > 0).astype(np.float32))
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss.numpy())
    assert float(loss.numpy()) < 0.5 * first
    assert any(n.startswith("layers.0.layers.0") for n, _ in model.named_parameters())  # the nested encoder


def test_wiring_errors_are_reported_where_they_happen():
    x = nn.Input((4,))
    with pytest.raises(ValueError, match="Linear"):
        nn.Linear(5, 2)(x)  # 4 features into a layer expecting 5
    other = nn.Input((4,))
    y = nn.Linear(4, 2)(x) + nn.Linear(4, 2)(other)
    with pytest.raises(ValueError, match="not in `inputs`"):
        nn.Model(x, y)
    with pytest.raises(TypeError):
        nn.Model(x, ax.ones(2))
    with pytest.raises(TypeError):
        bool(x)


def test_dynamic_dimensions_dtype_and_symbolic_hook_cleanup():
    seq = nn.Input((None, 8))  # variable sequence length
    out = nn.Linear(8, 2)(seq)
    assert out.shape == (None, None, 2)
    model = nn.Model(seq, out)
    assert model(_x(2, 5, 8)).shape == (2, 5, 2) and model(_x(3, 9, 8)).shape == (3, 9, 2)
    ids = nn.Input((6,), dtype=np.int64)
    emb = nn.Embedding(20, 4)(ids)
    assert emb.shape == (None, 6, 4)
    lin = nn.Linear(8, 2)  # plain eager calls are unaffected by the symbolic hook
    assert lin(_x(1, 8)).shape == (1, 2)


def test_export_compile_deepcopy_pickle():
    ax.manual_seed(3)
    inputs = nn.Input((6,))
    h = nn.GELU()(nn.LayerNorm(6)(inputs))
    model = nn.Model(inputs, nn.Linear(6, 2)(h)).eval()
    x = _x(4, 6)
    ref = model(x).numpy()
    out = ax.export(model, x, dynamic_batch=True).session().run(x.numpy()[:3])
    out = out[0] if isinstance(out, (list, tuple)) else out
    np.testing.assert_allclose(out, ref[:3], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ax.compile(model)(x).numpy(), ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(copy.deepcopy(model)(x).numpy(), ref)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model))(x).numpy(), ref)


def test_weight_norm_reparameterises_and_trains():
    ax.manual_seed(4)
    lin = nn.Linear(5, 3)
    w0 = lin.weight.numpy().copy()
    nn.utils.weight_norm(lin)
    names = {n for n, _ in lin.named_parameters()}
    assert names == {"weight_g", "weight_v", "bias"}
    x = _x(7, 5)
    np.testing.assert_allclose(lin(x).numpy(), x.numpy() @ w0.T + lin.bias.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lin.weight_g.numpy().ravel(), np.linalg.norm(w0, axis=1), rtol=1e-6)
    lin(x).sum().backward()
    assert lin.weight_g.grad is not None and lin.weight_v.grad is not None
    lin.weight_g.data[...] *= 2.0  # doubling g doubles every row of the weight
    np.testing.assert_allclose(lin(x).numpy() - lin.bias.numpy(), 2 * (x.numpy() @ w0.T), rtol=1e-5, atol=1e-5)
    copy.deepcopy(lin)
    pickle.loads(pickle.dumps(lin))
    nn.utils.remove_weight_norm(lin)
    assert {n for n, _ in lin.named_parameters()} == {"weight", "bias"}
    np.testing.assert_allclose(lin.weight.numpy(), 2 * w0, rtol=1e-5)


def test_spectral_norm_bounds_the_largest_singular_value():
    ax.manual_seed(5)
    lin = nn.Linear(6, 4)
    lin.weight.data[...] *= 10.0
    nn.utils.spectral_norm(lin)
    assert {n for n, _ in lin.named_parameters()} == {"weight_orig", "bias"}
    x = _x(3, 6)
    for _ in range(5):  # power iteration refines u, v in training mode
        lin(x)
    sigma = np.linalg.svd(lin.weight.numpy(), compute_uv=False)[0]
    assert abs(sigma - 1.0) < 1e-3
    lin.eval()
    out_eval = lin(x).numpy()
    np.testing.assert_allclose(lin(x).numpy(), out_eval)  # eval: no power-iteration updates
    lin.train()
    lin(x).sum().backward()
    assert lin.weight_orig.grad is not None
    conv = nn.utils.spectral_norm(nn.ConvTranspose2d(2, 3, 3))  # dim=1 for transposed convolutions
    conv(_x(1, 2, 5, 5))
    nn.utils.remove_spectral_norm(lin)
    assert {n for n, _ in lin.named_parameters()} == {"weight", "bias"}
