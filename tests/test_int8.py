"""INT8 arithmetic: exact integer products, accuracy, static calibration, export (axm / ONNX)."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import quantization as Q
from axyvora.ops import quant

R = np.random.default_rng(0)


@pytest.mark.parametrize("k", [1, 64, 1040, 1041, 3000])
def test_int8_matmul_is_exact(k):
    a = R.integers(-127, 128, (7, k)).astype(np.int8)
    b = R.integers(-127, 128, (5, k)).astype(np.int8)
    np.testing.assert_array_equal(quant.int8_matmul(a, b), a.astype(np.int64) @ b.astype(np.int64).T)
    extreme = np.full((2, k), 127, np.int8)
    np.testing.assert_array_equal(quant.int8_matmul(extreme, -extreme), np.full((2, 2), -127 * 127 * k))


def test_int8_linear_matches_reference_integer_formula():
    x = R.standard_normal((6, 3, 20)).astype(np.float32)
    lin = nn.Linear(20, 9)
    q = Q.Int8QuantizedLinear(lin)
    out = q(ax.tensor(x)).numpy()
    x2 = x.reshape(-1, 20)
    s_x = np.abs(x2).max(1, keepdims=True) / 127
    q_x = np.clip(np.rint(x2 / s_x), -127, 127).astype(np.int64)
    ref = (q_x @ q.qweight.numpy().astype(np.int64).T) * s_x * q.w_scale.numpy() + lin.bias.numpy()
    np.testing.assert_allclose(out.reshape(-1, 9), ref, rtol=1e-5, atol=1e-5)
    assert out.shape == (6, 3, 9)
    np.testing.assert_allclose(out, lin(ax.tensor(x)).detach().numpy(), atol=0.05)  # close to float


def _trained_mlp():
    ax.manual_seed(0)
    x = R.standard_normal((512, 16)).astype(np.float32)
    y = (x[:, :4].sum(1) > 0).astype(np.int64) + 2 * (x[:, 4] > 0)
    model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
    opt = ax.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(200):
        loss = F.cross_entropy(model(ax.tensor(x)), ax.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), x, y


@pytest.mark.parametrize("mode", ["dynamic", "static", "weight_only"])
def test_quantize_modes_keep_accuracy(mode):
    model, x, y = _trained_mlp()
    data = [x[i:i + 64] for i in range(0, 256, 64)] if mode == "static" else None
    qm = Q.quantize(model, dtype="int8", mode=mode, calibration_data=data)
    with ax.no_grad():
        ref = model(ax.tensor(x)).numpy().argmax(1)
        got = qm(ax.tensor(x)).numpy().argmax(1)
    assert (ref == got).mean() > 0.97
    kinds = {type(m).__name__ for m in qm.modules()}
    assert ("Int8QuantizedLinear" in kinds) == (mode != "weight_only")
    if mode == "static":
        assert all(m.act_scale > 0 for m in qm.modules() if isinstance(m, Q.Int8QuantizedLinear))
    assert Q.model_size_bytes(qm) < 0.35 * Q.model_size_bytes(model)
    assert all(type(m) is not Q.Int8QuantizedLinear for m in model.modules())  # original untouched


def test_quantize_errors():
    with pytest.raises(ValueError):
        Q.quantize(nn.Linear(2, 2), dtype="int4")
    with pytest.raises(ValueError, match="calibration_data"):
        Q.quantize(nn.Linear(2, 2), mode="static")
    assert isinstance(Q.quantize(nn.Linear(3, 2)), Q.Int8QuantizedLinear)


def test_int8_model_exports_to_axm_and_onnx(tmp_path):
    model, x, _ = _trained_mlp()
    qm = Q.quantize(model, mode="dynamic")
    with ax.no_grad():
        ref = qm(ax.tensor(x[:50])).numpy()
    path = str(tmp_path / "q.axm")
    ax.export(qm, x[:1], path, dynamic_batch=True)
    sess = ax.load_model(path)
    assert sess.graph.op_counts()["Int8Linear"] == 3
    np.testing.assert_allclose(sess.run(x[:50]), ref, rtol=1e-6, atol=1e-6)
    data = ax.onnx.export(qm, x[:1], dynamic_batch=True)
    ort = pytest.importorskip("onnxruntime")
    out = ort.InferenceSession(data, providers=["CPUExecutionProvider"]).run(None, {"input": x[:50]})[0]
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-4)
    static = Q.quantize(model, mode="static", calibration_data=[x[:128]])
    with ax.no_grad():
        sref = static(ax.tensor(x[:50])).numpy()
    sout = ort.InferenceSession(ax.onnx.export(static, x[:1], dynamic_batch=True),
                                providers=["CPUExecutionProvider"]).run(None, {"input": x[:50]})[0]
    np.testing.assert_allclose(sout, sref, rtol=1e-5, atol=1e-4)
