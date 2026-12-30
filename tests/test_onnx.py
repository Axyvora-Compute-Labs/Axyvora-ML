"""ONNX export / import.

Every case is checked three ways:

1. Axyvora eager output vs. the ONNX file re-imported with Axyvora's own importer
   (always runs: no third-party dependency);
2. vs. ONNX Runtime, and the file passes ``onnx.checker`` with full shape
   inference (runs when ``onnx`` / ``onnxruntime`` are installed; CI installs them).
"""

from __future__ import annotations

import inspect
import io
import json
import os
import struct

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.onnx import _proto
from axyvora.onnx.export import OnnxExportError
from axyvora.onnx.importer import OnnxImportError
from axyvora.quantization import quantize_dynamic

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError:  # pragma: no cover - exercised in minimal environments
    onnx = None
try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

needs_onnx = pytest.mark.skipif(onnx is None, reason="needs the `onnx` package (pip install axyvora-ml[onnx])")
needs_ort = pytest.mark.skipif(ort is None or onnx is None,
                               reason="needs `onnx` and `onnxruntime` (pip install axyvora-ml[onnx])")

RNG = np.random.default_rng(0)


def f32(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def _eager(model, inputs):
    if isinstance(model, nn.Module):
        model.eval()
    with ax.no_grad():
        out = model(*[ax.tensor(a) for a in inputs])
    return [o.numpy() for o in ax.tree.tree_leaves(out)]


def _ort_run(data, inputs):
    sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    return sess.run(None, {i.name: a for i, a in zip(sess.get_inputs(), inputs)})


def _roundtrip(model, example, *more, rtol=1e-5, atol=1e-6, check_ort=True, **export_kw):
    """Export ``model`` with ``example`` inputs; compare on ``example`` and every input tuple in ``more``."""
    example = example if isinstance(example, tuple) else (example,)
    data = ax.onnx.export(model, example, **export_kw)
    assert isinstance(data, bytes) and len(data) > 0
    imported = ax.onnx.load(data)
    use_ort = check_ort and ort is not None and onnx is not None
    if use_ort:
        onnx.checker.check_model(onnx.load_from_string(data), full_check=True)
    for inputs in (example,) + tuple(m if isinstance(m, tuple) else (m,) for m in more):
        ref = _eager(model, inputs)
        with ax.no_grad():
            back = imported(*inputs)
        back = back if isinstance(back, tuple) else (back,)
        assert len(back) == len(ref)
        for r, b in zip(ref, back):
            assert b.shape == r.shape and b.dtype == r.dtype, (b.shape, r.shape, b.dtype, r.dtype)
            np.testing.assert_allclose(b.numpy(), r, rtol=rtol, atol=atol)
        if use_ort:
            got = _ort_run(data, inputs)
            for r, g in zip(ref, got):
                assert g.shape == r.shape, (g.shape, r.shape)
                assert g.dtype == r.dtype, (g.dtype, r.dtype)
                np.testing.assert_allclose(g, r, rtol=rtol, atol=atol)
    return data


# --------------------------------------------------------------------------- #
# protobuf codec
# --------------------------------------------------------------------------- #
class TestProto:
    def test_varint_roundtrip_including_negative(self):
        for v in [0, 1, 127, 128, 300, 2**31, 2**62, -1, -2, -(2**63), 2**63 - 1]:
            msg = {"dims": [v], "data_type": 7, "name": "x"}
            out = _proto.decode("TensorProto", _proto.encode("TensorProto", msg))
            assert out["dims"] == [v] and out["data_type"] == 7 and out["name"] == "x"

    def test_unpacked_repeated_and_unknown_fields(self):
        # field 1 (dims) unpacked twice, an unknown varint field 99 and an unknown fixed64 field 98
        raw = (_proto._key(1, 0) + _proto._varint(3) + _proto._key(1, 0) + _proto._varint(4)
               + _proto._key(99, 0) + _proto._varint(5) + _proto._key(98, 1) + struct.pack("<d", 1.5)
               + _proto._key(8, 2) + _proto._varint(1) + b"w")
        out = _proto.decode("TensorProto", raw)
        assert out["dims"] == [3, 4] and out["name"] == "w"

    def test_unpacked_floats(self):
        raw = _proto._key(4, 5) + struct.pack("<f", 1.5) + _proto._key(4, 5) + struct.pack("<f", -2.0)
        assert _proto.decode("TensorProto", raw)["float_data"] == [1.5, -2.0]

    def test_truncated_message_raises(self):
        data = _proto.encode("TensorProto", {"name": "abcdef"})
        with pytest.raises(ValueError):
            _proto.decode("TensorProto", data[:-2])

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16, np.int8, np.uint8, np.int16,
                                       np.int32, np.int64, np.bool_, np.uint16])
    def test_tensor_roundtrip(self, dtype):
        x = RNG.standard_normal((2, 3)) * 10
        if np.issubdtype(dtype, np.unsignedinteger):
            # A negative float has no defined unsigned value (x86 wraps it, arm64 Linux warns), so
            # take magnitudes, and cover the top bit with the type's largest value.
            x = np.abs(x)
            x[0, 0] = np.iinfo(dtype).max
        arr = x.astype(dtype)
        t = _proto.decode("TensorProto", _proto.encode("TensorProto", _proto.tensor_proto("a", arr)))
        back = _proto.tensor_to_numpy(t)
        assert back.dtype == arr.dtype and back.shape == arr.shape
        np.testing.assert_array_equal(back, arr)

    def test_scalar_tensor(self):
        t = _proto.tensor_proto("s", np.asarray(3.5, dtype=np.float32))
        assert _proto.tensor_to_numpy(_proto.decode("TensorProto", _proto.encode("TensorProto", t))).shape == ()

    def test_typed_data_fields(self):
        assert _proto.tensor_to_numpy({"dims": [2], "data_type": 1, "float_data": [1.0, 2.0]}).tolist() == [1, 2]
        assert _proto.tensor_to_numpy({"dims": [2], "data_type": 7, "int64_data": [-1, 5]}).tolist() == [-1, 5]
        assert _proto.tensor_to_numpy({"dims": [2], "data_type": 3, "int32_data": [-1, 5]}).dtype == np.int8
        half = np.asarray([1.5, -2.0], dtype=np.float16)
        t = {"dims": [2], "data_type": 10, "int32_data": half.view(np.uint16).astype(int).tolist()}
        np.testing.assert_array_equal(_proto.tensor_to_numpy(t), half)

    def test_bfloat16_is_widened(self):
        vals = np.asarray([1.0, -2.5, 3.140625], dtype=np.float32)
        bits = (vals.view(np.uint32) >> 16).astype(np.uint16)
        t = {"dims": [3], "data_type": 16, "raw_data": bits.tobytes()}
        out = _proto.tensor_to_numpy(t)
        assert out.dtype == np.float32
        np.testing.assert_array_equal(out, vals)

    def test_wrong_element_count(self):
        with pytest.raises(ValueError, match="expected 6 values"):
            _proto.tensor_to_numpy({"dims": [2, 3], "data_type": 1, "float_data": [1.0]})

    def test_external_data(self, tmp_path):
        arr = np.arange(6, dtype=np.float32)
        (tmp_path / "w.bin").write_bytes(b"\0" * 8 + arr.tobytes())
        t = {"dims": [6], "data_type": 1, "data_location": 1,
             "external_data": [{"key": "location", "value": "w.bin"}, {"key": "offset", "value": "8"},
                               {"key": "length", "value": "24"}]}
        np.testing.assert_array_equal(_proto.tensor_to_numpy(t, str(tmp_path)), arr)

    def test_external_data_cannot_escape_model_dir(self, tmp_path):
        t = {"dims": [1], "data_type": 1, "data_location": 1,
             "external_data": [{"key": "location", "value": "../secret.bin"}]}
        with pytest.raises(ValueError, match="escapes"):
            _proto.tensor_to_numpy(t, str(tmp_path))

    @needs_onnx
    def test_matches_official_protobuf(self):
        node = helper.make_node("Gemm", ["x", "w"], ["y"], transB=1, alpha=0.5, name="g")
        graph = helper.make_graph([node], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3])],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 2])],
                                  [numpy_helper.from_array(f32(2, 3), "w")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        ours = _proto.decode("ModelProto", model.SerializeToString())
        assert ours["graph"]["node"][0]["op_type"] == "Gemm"
        attrs = {a["name"]: a for a in ours["graph"]["node"][0]["attribute"]}
        assert attrs["transB"]["i"] == 1 and abs(attrs["alpha"]["f"] - 0.5) < 1e-7
        # and re-encoding our dict is accepted by the official parser
        again = onnx.load_from_string(_proto.encode("ModelProto", ours))
        assert again.graph.node[0].op_type == "Gemm"
        assert again.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "n"


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
class TestModels:
    def test_mlp_dynamic_batch(self):
        model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3), nn.Softmax(-1))
        _roundtrip(model, f32(2, 4), f32(7, 4), f32(1, 4), dynamic_batch=True)

    def test_cnn_batchnorm_pooling(self):
        model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Conv2d(8, 4, 3, stride=2, padding=1, groups=4), nn.AvgPool2d(2), nn.Flatten(),
                              nn.Linear(4, 2))
        model[1].running_mean.data[:] = f32(8)
        model[1].running_var.data[:] = np.abs(f32(8)) + 0.5
        _roundtrip(model, f32(2, 3, 8, 8), f32(5, 3, 8, 8), dynamic_batch=True)

    def test_dilated_conv_and_padding_modes(self):
        model = nn.Sequential(nn.Conv2d(2, 3, 3, dilation=2, padding=2, bias=False),
                              nn.MaxPool2d(3, stride=2, padding=1), nn.AvgPool2d(2, stride=1, padding=1))
        _roundtrip(model, f32(1, 2, 9, 9))

    def test_conv1d_gelu(self):
        _roundtrip(nn.Sequential(nn.Conv1d(3, 4, 3, padding=1), nn.GELU(), nn.Conv1d(4, 2, 1)), f32(2, 3, 10),
                   f32(4, 3, 10), dynamic_batch=True)

    def test_conv_transpose(self):
        model = nn.Sequential(nn.ConvTranspose2d(3, 4, 3, stride=2, padding=1, output_padding=1), nn.Tanh())
        _roundtrip(model, f32(1, 3, 4, 4), f32(3, 3, 4, 4), dynamic_batch=True)

    def test_norms_and_activations(self):
        model = nn.Sequential(nn.LayerNorm(6), nn.Dropout(0.3), nn.GELU(approximate="tanh"), nn.Linear(6, 6),
                              nn.SiLU(), nn.RMSNorm(6), nn.ELU(), nn.LeakyReLU(0.2), nn.Softplus(), nn.Sigmoid())
        _roundtrip(model, f32(3, 6), f32(5, 6), dynamic_batch=True)

    def test_groupnorm_instancenorm(self):
        model = nn.Sequential(nn.GroupNorm(2, 4), nn.InstanceNorm2d(4, affine=True))
        _roundtrip(model, f32(2, 4, 3, 3), f32(3, 4, 3, 3), dynamic_batch=True)

    def test_embedding_int_inputs(self):
        model = nn.Embedding(10, 4)
        _roundtrip(model, np.array([[1, 2, 3]]), np.array([[9, 0, 4], [5, 5, 5]]), dynamic_batch=True)

    def test_transformer_dynamic_batch_and_sequence(self):
        model = nn.TransformerEncoderLayer(8, 2, 16, batch_first=True)
        _roundtrip(model, f32(2, 5, 8), f32(3, 7, 8), f32(1, 1, 8), rtol=1e-4, atol=1e-5,
                   dynamic_axes={0: {0: "batch", 1: "seq"}})

    def test_lstm_gru_multiple_outputs(self):
        _roundtrip(nn.LSTM(4, 6, batch_first=True), f32(2, 3, 4), f32(5, 3, 4), rtol=1e-4, atol=1e-6,
                   dynamic_batch=True)
        _roundtrip(nn.GRU(4, 5, num_layers=2, bidirectional=True), f32(3, 2, 4), rtol=1e-4, atol=1e-6)

    def test_int8_quantized_model_keeps_int8_weights(self):
        model = quantize_dynamic(nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)))
        data = _roundtrip(model, f32(2, 16), f32(9, 16), dynamic_batch=True)
        m = _proto.decode("ModelProto", data)
        int8_weights = [t for t in m["graph"]["initializer"]
                        if t["data_type"] == _proto.DataType.INT8 and len(t["dims"]) == 2]
        assert len(int8_weights) == 2  # (plus 1-D int8 zero points)
        assert not any(t["data_type"] == _proto.DataType.FLOAT and len(t["dims"]) == 2
                       for t in m["graph"]["initializer"])  # no float copy of the weights
        assert [n["op_type"] for n in m["graph"]["node"]].count("DequantizeLinear") == 2
        # int8 weights stay int8 after re-import (buffers, not floats)
        imp = ax.onnx.load(data)
        assert sum(1 for _, b in imp.named_buffers() if b.dtype == np.int8 and b.ndim == 2) == 2

    def test_quantized_conv(self):
        model = quantize_dynamic(nn.Sequential(nn.Conv2d(2, 4, 3), nn.ReLU()), layer_types=[nn.Conv2d])
        _roundtrip(model, f32(1, 2, 6, 6))

    def test_function_with_multiple_inputs_and_dict_output(self):
        def fn(a, b):
            return {"sum": a + b, "prod": (a * b).sum(axis=-1)}

        data = _roundtrip(fn, (f32(2, 3), f32(2, 3)), (f32(4, 3), f32(4, 3)), dynamic_batch=True,
                          input_names=["a", "b"])
        m = _proto.decode("ModelProto", data)
        assert [i["name"] for i in m["graph"]["input"]] == ["a", "b"]
        assert len(m["graph"]["output"]) == 2

    def test_output_is_an_input_and_a_weight(self):
        w = ax.tensor(f32(3))
        _roundtrip(lambda x: (x, w * 1.0, x + w), f32(2, 3))

    def test_metadata_and_names(self):
        data = ax.onnx.export(nn.Linear(3, 2), f32(1, 3), input_names=["features"], output_names=["logits"],
                              metadata={"labels": ["a", "b"], "version": "1.2"})
        m = _proto.decode("ModelProto", data)
        meta = {e["key"]: e["value"] for e in m["metadata_props"]}
        assert json.loads(meta["labels"]) == ["a", "b"] and meta["version"] == "1.2"
        assert m["opset_import"][0]["version"] == ax.onnx.OPSET and m["ir_version"] == ax.onnx.IR_VERSION
        assert m["graph"]["input"][0]["name"] == "features" and m["graph"]["output"][0]["name"] == "logits"
        assert ax.onnx.load(data).metadata["version"] == "1.2"

    def test_weights_are_named_after_parameters(self):
        model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
        names = {t["name"] for t in _proto.decode("ModelProto", ax.onnx.export(model, f32(2, 3)))["graph"]
                 ["initializer"]}
        assert {"0.weight", "0.bias", "2.weight", "2.bias"} <= names


# --------------------------------------------------------------------------- #
# operator coverage (functions of tensors)
# --------------------------------------------------------------------------- #
POS = np.abs(f32(3, 4)) + 0.1

UNARY_CASES = {
    "abs": lambda x: x.abs(), "neg": lambda x: -x, "exp": ax.exp, "log": lambda x: ax.log(x.abs() + 1),
    "sqrt": lambda x: ax.sqrt(x.abs()), "reciprocal": lambda x: 1.0 / (x.abs() + 1), "sin": ax.sin, "cos": ax.cos,
    "tan": lambda x: ax.tan(x * 0.3), "tanh": ax.tanh, "sigmoid": ax.sigmoid, "relu": ax.relu, "floor": ax.floor,
    "ceil": ax.ceil, "sign": ax.sign, "erf": ax.erf, "atan": ax.arctan, "expm1": ax.expm1,
    "log1p": lambda x: ax.log1p(x.abs()), "round": ax.round, "round2": lambda x: ax.round(x, 2),
    "pow3": lambda x: x ** 3, "pow2": lambda x: x ** 2, "pow_half": lambda x: x.abs() ** 0.5,
    "pow_neg1": lambda x: (x.abs() + 1) ** -1, "pow_tensor": lambda x: (x.abs() + 1) ** (x * 0.5),
    "clip": lambda x: ax.clip(x, -0.5, 0.5), "clip_lo": lambda x: ax.clip(x, -0.5, None),
    "clip_hi": lambda x: ax.clip(x, None, 0.25), "softplus_beta": lambda x: F.softplus(x * 10, beta=2.0),
    "logsigmoid": F.logsigmoid, "elu": F.elu, "leaky": lambda x: F.leaky_relu(x, 0.1), "silu": F.silu,
    "gelu": F.gelu, "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "softmax": lambda x: F.softmax(x, axis=0), "log_softmax": lambda x: F.log_softmax(x, axis=-1),
    "cast_f64": lambda x: x.astype(np.float64) * 2, "cast_int": lambda x: (x * 10).astype(np.int32),
}


@pytest.mark.parametrize("name", sorted(UNARY_CASES))
def test_unary_ops(name):
    _roundtrip(UNARY_CASES[name], f32(3, 4), f32(5, 4), dynamic_batch=True, rtol=1e-5, atol=1e-6)


BINARY_CASES = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
    "div": lambda a, b: a / (b.abs() + 1), "max": ax.maximum, "min": ax.minimum, "matmul": lambda a, b: a @ b.T,
    "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b, "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
    "eq": lambda a, b: ax.equal(ax.round(a), ax.round(b)), "ne": lambda a, b: ax.not_equal(ax.round(a), ax.round(b)),
    "and": lambda a, b: ax.logical_and(a > 0, b > 0), "or": lambda a, b: ax.logical_or(a > 0, b > 0),
    "xor": lambda a, b: ax.logical_xor(a > 0, b > 0), "not": lambda a, b: ax.logical_not(a > b),
    "where": lambda a, b: ax.where(a > b, a, b * 2), "mod": lambda a, b: ax.remainder(a * 3, b.abs() + 0.5),
    "mod_neg_divisor": lambda a, b: ax.remainder(a * 3, -(b.abs() + 0.5)),
    "floordiv": lambda a, b: ax.floor_divide(a * 3, b.abs() + 0.5), "broadcast": lambda a, b: a[:, :1] * b[:1],
    "concat": lambda a, b: ax.concatenate([a, b, a], axis=1), "stack": lambda a, b: ax.stack([a, b], axis=1),
    "einsum": lambda a, b: ax.einsum("ij,kj->ik", a, b), "promote_scalar": lambda a, b: a * 2 + 1,
}


@pytest.mark.parametrize("name", sorted(BINARY_CASES))
def test_binary_ops(name):
    _roundtrip(BINARY_CASES[name], (f32(3, 4), f32(3, 4)), (f32(6, 4), f32(6, 4)), dynamic_batch=True)


def test_integer_arithmetic_matches_numpy():
    a = np.array([[7, -7, 5, -5, 0]], dtype=np.int64)
    b = np.array([[2, 2, -3, -3, 4]], dtype=np.int64)

    def fn(x, y):
        return ax.floor_divide(x, y), ax.remainder(x, y), x * y - y, x / y, ax.maximum(x, y)

    _roundtrip(fn, (a, b))


def test_dtype_promotion_int_and_float():
    _roundtrip(lambda i, x: i + x, (np.array([[1, 2, 3]], dtype=np.int32), f32(1, 3)))
    _roundtrip(lambda i: i.sum(axis=1), (np.array([[1, 2, 3]], dtype=np.int32),))
    _roundtrip(lambda i: i.mean(), (np.array([[1, 2, 3]], dtype=np.int64),))


REDUCTION_CASES = {
    "sum": lambda x: x.sum(axis=1), "sum_all": lambda x: x.sum(), "mean_keep": lambda x: x.mean(axis=0, keepdims=True),
    "max": lambda x: x.max(axis=-1), "min_all": lambda x: x.min(), "prod": lambda x: x.prod(axis=1),
    "var": lambda x: x.var(axis=1), "var_ddof": lambda x: ax.var(x, axis=0, ddof=1),
    "std": lambda x: ax.std(x, axis=1, keepdims=True), "var_all_ddof": lambda x: ax.var(x, ddof=1),
    "logsumexp": lambda x: ax.logsumexp(x, axis=1), "logsumexp_keep": lambda x: ax.logsumexp(x, axis=0, keepdims=True),
    "argmax": lambda x: ax.argmax(x, axis=1), "argmin_keep": lambda x: ax.argmin(x, axis=0, keepdims=True),
    "argmax_all": lambda x: ax.argmax(x), "all": lambda x: ax.all(x > -1, axis=1), "any": lambda x: ax.any(x > 1),
    "cumsum": lambda x: ax.cumsum(x, axis=1), "cumsum_flat": lambda x: ax.cumsum(x),
    "argsort": lambda x: ax.argsort(x, axis=1), "sort_desc": lambda x: ax.sort(x, axis=-1, descending=True),
    "topk": lambda x: ax.topk(x, 2, axis=1),
}


@pytest.mark.parametrize("name", sorted(REDUCTION_CASES))
def test_reductions(name):
    _roundtrip(REDUCTION_CASES[name], f32(3, 5), f32(6, 5), dynamic_batch=True)


SHAPE_CASES = {
    "reshape": lambda x: x.reshape(x.shape[0], 2, -1), "transpose": lambda x: x.T, "permute": lambda x: x.mT,
    "flatten": lambda x: ax.flatten(x), "unsqueeze": lambda x: x[:, None, :, None],
    "expand_dims_neg": lambda x: ax.expand_dims(x, -1), "squeeze": lambda x: x[:, :1].squeeze(1),
    "unflatten": lambda x: ax.unflatten(x, 1, (2, 3)), "broadcast_to": lambda x: ax.broadcast_to(x[:, :1], x.shape),
    "tile": lambda x: ax.tile(x, (2, 1)), "tile_more": lambda x: ax.tile(x, (2, 1, 3)),
    "repeat": lambda x: ax.repeat(x, 2, axis=1), "repeat_flat": lambda x: ax.repeat(x, 2),
    "pad": lambda x: ax.pad(x, ((0, 0), (1, 2)), value=-1.0), "flip": lambda x: ax.flip(x, axis=1),
    "flip_all": lambda x: ax.flip(x), "tril": lambda x: ax.tril(x), "triu_k": lambda x: ax.triu(x, 1),
    "split": lambda x: ax.split(x, 3, axis=1),
}


@pytest.mark.parametrize("name", sorted(SHAPE_CASES))
def test_shape_ops(name):
    _roundtrip(SHAPE_CASES[name], f32(3, 6), f32(5, 6), dynamic_batch=True)


INDEX_CASES = {
    "slice": lambda x, i: x[:, 1:3], "neg_slice": lambda x, i: x[:, -3:-1], "step": lambda x, i: x[:, ::2],
    "neg_step": lambda x, i: x[:, ::-1], "neg_step_range": lambda x, i: x[:, 4:1:-2], "int": lambda x, i: x[:, 2],
    "int_last": lambda x, i: x[:, -1], "first_row": lambda x, i: x[0], "ellipsis": lambda x, i: x[..., 1],
    "newaxis": lambda x, i: x[:, None, 2:], "tensor_idx": lambda x, i: x[:, i],
    "tensor_idx_rows": lambda x, i: x[i[:2] % 2], "two_tensor_adjacent": lambda x, i: x[i[:2, None] % 4, i[None, :3]],
    "int_and_tensor": lambda x, i: x[1, i], "mixed_adjacent": lambda x, i: x[i[:1] * 0, i[:1]],
    "take_along_axis": lambda x, i: ax.take_along_axis(x, ax.argsort(x, axis=1), axis=1),
    "gather_neg": lambda x, i: x[:, i - 6],
}


@pytest.mark.parametrize("name", sorted(INDEX_CASES))
def test_indexing(name):
    idx = np.array([0, 3, 5, 1], dtype=np.int64)
    _roundtrip(INDEX_CASES[name], (f32(4, 6), idx))


def test_boolean_mask_index_static_shapes():
    mask = np.array([True, False, True, True])
    _roundtrip(lambda x, m: x[m], (f32(4, 3), mask), check_ort=True)


def test_three_dim_advanced_indexing_non_adjacent():
    i = np.array([0, 2, 1], dtype=np.int64)
    j = np.array([1, 0, 1], dtype=np.int64)
    _roundtrip(lambda x, a, b: x[a, :, b], (f32(3, 4, 2), i, j))
    _roundtrip(lambda x, a, b: x[:, a, b], (f32(2, 3, 2), i, j))


def test_nan_handling():
    x = np.array([[np.nan, np.inf, -np.inf, 1.0]], dtype=np.float32)
    _roundtrip(lambda t: (ax.isnan(t), ax.isinf(t), ax.isfinite(t), ax.nan_to_num(t)), x)
    _roundtrip(lambda t: ax.nan_to_num(t, nan=1.0, posinf=2.0, neginf=-3.0), x)


def test_dynamic_creation_ops():
    def fn(x):
        n = x.shape[0]
        return x + ax.arange(n, dtype=np.float32)[:, None] + ax.zeros((n, 1)) + ax.ones_like(x) + ax.full(
            (n, x.shape[1]), 2.0)

    _roundtrip(fn, f32(3, 4), f32(6, 4), dynamic_batch=True)


def test_dynamic_shape_arithmetic():
    # reshape sizes like batch*seq are recomputed at run time from Shape ops
    def fn(x):
        b, s, d = x.shape
        return x.reshape(b * s, d).sum(axis=-1).reshape(b, s)

    _roundtrip(fn, f32(2, 3, 4), f32(5, 7, 4), dynamic_axes={0: {0: "batch", 1: "seq"}})


# --------------------------------------------------------------------------- #
# errors and extension points
# --------------------------------------------------------------------------- #
class TestErrors:
    def test_unsupported_op_is_reported(self):
        with pytest.raises(OnnxExportError, match="Inv: matrix inverse"):
            ax.onnx.export(lambda a: ax.linalg.inv(a), f32(3, 3))

    def test_requires_example_inputs(self):
        with pytest.raises(ValueError, match="example_inputs"):
            ax.onnx.export(nn.Linear(2, 2))

    def test_only_opset_17(self):
        with pytest.raises(ValueError, match="opset"):
            ax.onnx.export(nn.Linear(2, 2), f32(1, 2), opset=13)

    def test_register_custom_op(self):
        from axyvora._tensor import Function

        class CubeOp(Function):
            @staticmethod
            def forward(ctx, x):
                return x * x * x

        with pytest.raises(OnnxExportError, match="CubeOp"):
            ax.onnx.export(lambda t: CubeOp.apply(t), f32(2, 2))

        @ax.onnx.register_op(CubeOp.op_name)
        def _cube(b, n):
            x = n.inputs[0]
            return b.node("Mul", [b.node("Mul", [x, x]), x])

        try:
            _roundtrip(lambda t: CubeOp.apply(t) + 1.0, f32(2, 3))
        finally:
            from axyvora.onnx.export import _TRANSLATORS

            _TRANSLATORS.pop(CubeOp.op_name, None)

    def test_static_attribute_that_depends_on_dynamic_dim(self):
        def fn(x):  # pooling kernel size depends on the (dynamic) width
            return F.avg_pool2d(x, (1, x.shape[3]))

        with pytest.raises(Exception, match="dynamic"):
            ax.onnx.export(fn, f32(1, 1, 2, 4), dynamic_axes={0: {3: "w"}})

    def test_import_unsupported_op(self):
        m = {"graph": {"node": [{"op_type": "NonMaxSuppression", "input": ["x"], "output": ["y"]}],
                       "input": [], "output": []}, "opset_import": [{"domain": "", "version": 17}]}
        with pytest.raises(OnnxImportError, match="NonMaxSuppression"):
            ax.onnx.load(_proto.encode("ModelProto", m))

    def test_import_custom_domain(self):
        m = {"graph": {"node": [{"op_type": "Gelu", "domain": "com.microsoft", "input": ["x"], "output": ["y"]}]},
             "opset_import": [{"domain": "", "version": 17}]}
        with pytest.raises(OnnxImportError, match="com.microsoft"):
            ax.onnx.load(_proto.encode("ModelProto", m))

    def test_import_wrong_number_of_inputs(self):
        imp = ax.onnx.load(ax.onnx.export(nn.Linear(3, 2), f32(1, 3)))
        with pytest.raises(TypeError, match="expected 1 inputs"):
            imp(f32(1, 3), f32(1, 3))


# --------------------------------------------------------------------------- #
# import: sessions, training, files, serving, CLI
# --------------------------------------------------------------------------- #
class TestImport:
    def test_imported_model_is_trainable_and_matches_gradients(self):
        ax.manual_seed(0)  # independent of the global RNG state other tests leave behind
        model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
        x = f32(16, 4)
        y = np.tanh(x @ np.array([[0.5], [-1.0], [0.25], [0.8]], np.float32))  # a learnable target
        imp = ax.onnx.load(ax.onnx.export(model, x[:2], dynamic_batch=True))
        assert len(list(imp.parameters())) == 4
        # gradients agree with the original model
        model.zero_grad()
        F.mse_loss(model(ax.tensor(x)), ax.tensor(y)).backward()
        loss = F.mse_loss(imp(x), ax.tensor(y))
        loss.backward()
        ref = sorted(np.sort(p.grad.numpy().ravel()).tolist() for p in model.parameters())
        got = sorted(np.sort(p.grad.numpy().ravel()).tolist() for p in imp.parameters())
        for r, g in zip(ref, got):
            np.testing.assert_allclose(g, r, rtol=1e-5, atol=1e-6)
        # and fine-tuning reduces the loss
        opt = ax.optim.Adam(imp.parameters(), lr=1e-2)
        first = float(loss.item())
        for _ in range(50):
            opt.zero_grad()
            loss = F.mse_loss(imp(x), ax.tensor(y))
            loss.backward()
            opt.step()
        assert float(loss.item()) < 0.5 * first

    def test_keyword_inputs(self):
        imp = ax.onnx.load(ax.onnx.export(lambda a, b: a - b, (f32(1, 2), f32(1, 2)), input_names=["a", "b"]))
        a, b = f32(1, 2), f32(1, 2)
        np.testing.assert_allclose(imp(b=b, a=a).numpy(), a - b)

    def test_load_session_and_load_model(self, tmp_path):
        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        path = str(tmp_path / "m.onnx")
        ax.onnx.export(model, f32(2, 4), path, dynamic_batch=True, metadata={"task": "demo"})
        for sess in (ax.onnx.load_session(path), ax.load_model(path)):
            assert isinstance(sess, ax.InferenceSession)
            assert sess.dynamic_batch and sess.metadata["task"] == "demo"
            assert sess.metadata["source_format"] == "onnx"
            for n in (1, 3, 11):
                x = f32(n, 4)
                np.testing.assert_allclose(sess.run(x), _eager(model, (x,))[0], rtol=1e-5, atol=1e-6)

    def test_session_from_onnx_with_dynamic_sequence(self, tmp_path):
        model = nn.TransformerEncoderLayer(8, 2, 16, batch_first=True)
        path = str(tmp_path / "t.onnx")
        ax.onnx.export(model, f32(2, 5, 8), path, dynamic_axes={0: {0: "batch", 1: "seq"}})
        sess = ax.load_model(path, dim_sizes={"seq": 4})
        assert sess.inputs[0].shape == ("batch", "seq", 8)
        x = f32(3, 9, 8)
        np.testing.assert_allclose(sess.run(x), _eager(model, (x,))[0], rtol=1e-4, atol=1e-5)

    def test_axm_to_onnx_conversion(self, tmp_path):
        model = quantize_dynamic(nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)))
        axm = str(tmp_path / "m.axm")
        ax.export(model, f32(3, 4), axm, dynamic_batch=True)
        prog = ax.ExportedProgram.load(axm)
        assert prog.example_dims == {"batch": 3}
        data = ax.onnx.export(axm, path=str(tmp_path / "m.onnx"))
        x = f32(5, 4)
        with ax.no_grad():
            np.testing.assert_allclose(ax.onnx.load(data)(x).numpy(), _eager(model, (x,))[0], rtol=1e-5, atol=1e-6)
        assert os.path.getsize(tmp_path / "m.onnx") == len(data)

    def test_old_axm_without_example_dims(self, tmp_path):
        # files written before example_dims existed still convert (dims default to 2 for probing)
        prog = ax.export(nn.Linear(3, 2), f32(4, 3), dynamic_batch=True)
        prog.example_dims = {}
        data = ax.onnx.export(prog)
        x = f32(6, 3)
        with ax.no_grad():
            assert ax.onnx.load(data)(x).shape == (6, 2)

    def test_load_model_rejects_onnx_options_for_axm(self, tmp_path):
        p = str(tmp_path / "m.axm")
        ax.export(nn.Linear(2, 2), f32(1, 2), p)
        with pytest.raises(TypeError):
            ax.load_model(p, dim_sizes={"batch": 3})

    def test_serving_an_onnx_file(self, tmp_path):
        from axyvora.serving import ModelServer
        from axyvora.serving.client import ModelClient

        model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
        path = str(tmp_path / "m.onnx")
        ax.onnx.export(model, f32(1, 3), path, dynamic_batch=True)
        with ModelServer({"m": path}, port=0) as server:
            client = ModelClient(server.url)
            assert client.metadata("m")["inputs"][0]["shape"] == ["batch", 3]
            x = f32(5, 3)
            out = client.predict("m", x)["output"]
            np.testing.assert_allclose(np.asarray(out), _eager(model, (x,))[0], rtol=1e-5, atol=1e-5)

    def test_cli_commands_accept_onnx(self, tmp_path, capsys):
        from axyvora.cli import main

        model = nn.Sequential(nn.Linear(3, 2))
        path = str(tmp_path / "m.onnx")
        ax.onnx.export(model, f32(1, 3), path, dynamic_batch=True)
        assert main(["inspect", path]) == 0
        assert "batch" in capsys.readouterr().out
        x = f32(2, 3)
        np.save(tmp_path / "x.npy", x)
        assert main(["predict", path, "--input", str(tmp_path / "x.npy")]) == 0
        out = json.loads(capsys.readouterr().out)
        np.testing.assert_allclose(np.asarray(out["output"]), _eager(model, (x,))[0], rtol=1e-5, atol=1e-6)
        assert main(["benchmark", path, "--iters", "3", "--warmup", "1", "--batch-size", "4"]) == 0
        capsys.readouterr()
        # and the converter command
        axm = str(tmp_path / "m.axm")
        ax.export(model, f32(1, 3), axm, dynamic_batch=True)
        out_path = str(tmp_path / "conv.onnx")
        assert main(["convert", axm, out_path]) == 0
        assert os.path.exists(out_path)
        back = str(tmp_path / "back.axm")
        assert main(["convert", out_path, back]) == 0
        np.testing.assert_allclose(ax.load_model(back).run(x), _eager(model, (x,))[0], rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------- #
# import of ONNX graphs written by other tools (built with onnx.helper)
# --------------------------------------------------------------------------- #
def _model(nodes, inputs, outputs, inits=(), opset=17):
    g = helper.make_graph(nodes, "g", inputs, outputs, list(inits))
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    return m.SerializeToString()


def _vi(name, shape, elem=None):
    return helper.make_tensor_value_info(name, elem or TensorProto.FLOAT, shape)


def _compare_with_ort(data, feeds, rtol=1e-5, atol=1e-6):
    ref = _ort_run(data, feeds)
    imp = ax.onnx.load(data)
    with ax.no_grad():
        got = imp(*feeds)
    got = got if isinstance(got, tuple) else (got,)
    for r, g in zip(ref, got):
        assert g.shape == r.shape and g.dtype == r.dtype, (g.shape, r.shape, g.dtype, r.dtype)
        np.testing.assert_allclose(g.numpy(), r, rtol=rtol, atol=atol)
    return imp


@needs_ort
class TestForeignGraphs:
    def test_pytorch_style_dynamic_reshape(self):
        """Shape -> Gather -> Unsqueeze -> Concat -> Reshape, the pattern torch.onnx emits for x.view(B, -1)."""
        nodes = [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("Constant", [], ["zero"], value=numpy_helper.from_array(np.array(0, np.int64))),
            helper.make_node("Gather", ["s", "zero"], ["b"], axis=0),
            helper.make_node("Unsqueeze", ["b", "ax0"], ["b1"]),
            helper.make_node("Concat", ["b1", "minus1"], ["shape"], axis=0),
            helper.make_node("Reshape", ["x", "shape"], ["flat"]),
            helper.make_node("Gemm", ["flat", "w", "bias"], ["y"], transB=1, alpha=1.0, beta=1.0),
        ]
        inits = [numpy_helper.from_array(np.array([0], np.int64), "ax0"),
                 numpy_helper.from_array(np.array([-1], np.int64), "minus1"),
                 numpy_helper.from_array(f32(5, 12), "w"), numpy_helper.from_array(f32(5), "bias")]
        data = _model(nodes, [_vi("x", ["N", 3, 4])], [_vi("y", ["N", 5])], inits)
        _compare_with_ort(data, [f32(2, 3, 4)])
        _compare_with_ort(data, [f32(7, 3, 4)])
        sess = ax.onnx.load_session(data)
        assert sess.dynamic_batch is False and sess.inputs[0].shape[0] == "N"
        x = f32(9, 3, 4)
        np.testing.assert_allclose(sess.run(x), _ort_run(data, [x])[0], rtol=1e-5, atol=1e-6)

    def test_conv_auto_pad_bn_pool_opset11(self):
        nodes = [
            helper.make_node("Conv", ["x", "w"], ["c"], auto_pad="SAME_UPPER", strides=[2, 2]),
            helper.make_node("BatchNormalization", ["c", "g", "b", "m", "v"], ["bn"], epsilon=1e-3),
            helper.make_node("Relu", ["bn"], ["r"]),
            helper.make_node("AveragePool", ["r"], ["p"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
            helper.make_node("GlobalAveragePool", ["p"], ["gp"]),
            helper.make_node("Squeeze", ["gp"], ["sq"], axes=[2, 3]),
            helper.make_node("Softmax", ["sq"], ["y"], axis=1),
        ]
        inits = [numpy_helper.from_array(f32(4, 3, 3, 3), "w"), numpy_helper.from_array(f32(4), "g"),
                 numpy_helper.from_array(f32(4), "b"), numpy_helper.from_array(f32(4), "m"),
                 numpy_helper.from_array(np.abs(f32(4)) + 0.5, "v")]
        data = _model(nodes, [_vi("x", [2, 3, 7, 7])], [_vi("y", [2, 4])], inits, opset=11)
        _compare_with_ort(data, [f32(2, 3, 7, 7)])

    def test_softmax_opset11_coerces_to_2d(self):
        nodes = [helper.make_node("Softmax", ["x"], ["y"], axis=1)]
        data = _model(nodes, [_vi("x", [2, 3, 4])], [_vi("y", [2, 3, 4])], opset=11)
        _compare_with_ort(data, [f32(2, 3, 4)])

    def test_split_slice_concat_transpose(self):
        nodes = [
            helper.make_node("Split", ["x", "sizes"], ["a", "b"], axis=1),
            helper.make_node("Slice", ["b", "st", "en", "axs", "steps"], ["bs"]),
            helper.make_node("Transpose", ["a"], ["at"], perm=[0, 2, 1]),
            helper.make_node("MatMul", ["at", "bs"], ["mm"]),
            helper.make_node("Concat", ["mm", "mm"], ["y"], axis=-1),
        ]
        inits = [numpy_helper.from_array(np.array([2, 3], np.int64), "sizes"),
                 numpy_helper.from_array(np.array([3, 0], np.int64), "st"),
                 numpy_helper.from_array(np.array([0, 9], np.int64), "en"),
                 numpy_helper.from_array(np.array([2, 1], np.int64), "axs"),
                 numpy_helper.from_array(np.array([-1, 2], np.int64), "steps")]
        data = _model(nodes, [_vi("x", [2, 5, 4])], [_vi("y", None)], inits)
        _compare_with_ort(data, [f32(2, 5, 4)])

    def test_misc_ops(self):
        nodes = [
            helper.make_node("LayerNormalization", ["x", "s", "bb"], ["ln"], axis=-1, epsilon=1e-5),
            helper.make_node("HardSwish", ["ln"], ["hs"]),
            helper.make_node("PRelu", ["hs", "slope"], ["pr"]),
            helper.make_node("Selu", ["pr"], ["se"]),
            helper.make_node("Softsign", ["se"], ["ss"]),
            helper.make_node("Clip", ["ss", "lo", ""], ["cl"]),
            helper.make_node("ReduceSumSquare", ["cl"], ["rss"], axes=[1], keepdims=1),
            helper.make_node("ReduceL2", ["cl"], ["rl2"], axes=[1], keepdims=1),
            helper.make_node("Sum", ["rss", "rl2", "rss"], ["sm"]),
            helper.make_node("Mean", ["sm", "rl2"], ["y"]),
            helper.make_node("TopK", ["cl", "k"], ["tv", "ti"], axis=1, largest=1),
            helper.make_node("CumSum", ["cl", "axis1"], ["cs"], exclusive=1, reverse=1),
            helper.make_node("ArgMax", ["cl"], ["am"], axis=1, keepdims=0, select_last_index=1),
            helper.make_node("Expand", ["s", "eshape"], ["ex"]),
            helper.make_node("Where", ["cond", "cl", "ex"], ["wh"]),
        ]
        inits = [numpy_helper.from_array(f32(6), "s"), numpy_helper.from_array(f32(6), "bb"),
                 numpy_helper.from_array(np.full(6, 0.25, np.float32), "slope"),
                 numpy_helper.from_array(np.array(-0.3, np.float32), "lo"),
                 numpy_helper.from_array(np.array([3], np.int64), "k"),
                 numpy_helper.from_array(np.array(1, np.int64), "axis1"),
                 numpy_helper.from_array(np.array([3, 6], np.int64), "eshape")]
        outs = [_vi("y", None), _vi("tv", None), _vi("ti", None, TensorProto.INT64), _vi("cs", None),
                _vi("am", None, TensorProto.INT64), _vi("wh", None)]
        data = _model(nodes, [_vi("x", [3, 6]), _vi("cond", [3, 6], TensorProto.BOOL)], outs, inits)
        x = f32(3, 6)
        x[0, 1] = x[0, 4] = 5.0  # ties for ArgMax(select_last_index) / TopK order
        _compare_with_ort(data, [x, RNG.standard_normal((3, 6)) > 0], rtol=1e-5, atol=1e-5)

    def test_integer_div_mod_and_quantization(self):
        nodes = [
            helper.make_node("Div", ["a", "b"], ["d"]),
            helper.make_node("Mod", ["a", "b"], ["m"], fmod=0),
            helper.make_node("Mod", ["a", "b"], ["fm"], fmod=1),
            helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["dq"]),
        ]
        inits = [numpy_helper.from_array(np.array(0.05, np.float32), "scale"),
                 numpy_helper.from_array(np.array(10, np.uint8), "zp")]
        outs = [_vi("d", None, TensorProto.INT64), _vi("m", None, TensorProto.INT64),
                _vi("fm", None, TensorProto.INT64), _vi("q", None, TensorProto.UINT8), _vi("dq", None)]
        data = _model(nodes, [_vi("a", [6], TensorProto.INT64), _vi("b", [6], TensorProto.INT64), _vi("x", [8])],
                      outs, inits)
        a = np.array([7, -7, 7, -7, 0, 9], np.int64)
        b = np.array([2, 2, -2, -2, 3, 4], np.int64)
        x = np.array([-1.0, -0.5, 0.0, 0.024, 0.025, 0.075, 5.0, 100.0], np.float32)
        _compare_with_ort(data, [a, b, x])

    def test_conv1d_pads_maxpool_ceil_free(self):
        nodes = [helper.make_node("Conv", ["x", "w", "bias"], ["c"], pads=[1, 2], dilations=[2]),
                 helper.make_node("MaxPool", ["c"], ["y"], kernel_shape=[2], strides=[2])]
        inits = [numpy_helper.from_array(f32(4, 3, 3), "w"), numpy_helper.from_array(f32(4), "bias")]
        data = _model(nodes, [_vi("x", [2, 3, 9])], [_vi("y", None)], inits)
        _compare_with_ort(data, [f32(2, 3, 9)])

    def test_constant_of_shape_and_range_with_dynamic_batch(self):
        nodes = [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("ConstantOfShape", ["s"], ["ones"], value=numpy_helper.from_array(np.ones(1, np.float32))),
            helper.make_node("Gather", ["s", "zero"], ["n"], axis=0),
            helper.make_node("Cast", ["n"], ["nf"], to=TensorProto.FLOAT),
            helper.make_node("Range", ["fzero", "nf", "fone"], ["r"]),
            helper.make_node("Unsqueeze", ["r", "ax1"], ["r2"]),
            helper.make_node("Add", ["x", "ones"], ["t"]),
            helper.make_node("Mul", ["t", "r2"], ["y"]),
        ]
        inits = [numpy_helper.from_array(np.array(0, np.int64), "zero"),
                 numpy_helper.from_array(np.array(0.0, np.float32), "fzero"),
                 numpy_helper.from_array(np.array(1.0, np.float32), "fone"),
                 numpy_helper.from_array(np.array([1], np.int64), "ax1")]
        data = _model(nodes, [_vi("x", ["B", 3])], [_vi("y", ["B", 3])], inits)
        _compare_with_ort(data, [f32(4, 3)])
        sess = ax.onnx.load_session(data)
        for n in (1, 6):
            x = f32(n, 3)
            np.testing.assert_allclose(sess.run(x), _ort_run(data, [x])[0], rtol=1e-6)


    def test_operators_whose_results_were_wrong(self):
        """Flatten with a negative axis gave another shape, large int64 quotients went through float64, x ** int64
        and CumSum of int32 changed the type, TopK of unsigned integers put 0 first."""
        big = 2 ** 62 + 1
        nodes = [helper.make_node("Flatten", ["x"], ["f"], axis=-1),
                 helper.make_node("Flatten", ["x"], ["f3"], axis=-3),
                 helper.make_node("Div", ["a", "b"], ["d"]), helper.make_node("Pow", ["x", "e"], ["p"]),
                 helper.make_node("Pow", ["i", "x0"], ["pi"]), helper.make_node("CumSum", ["i", "zero"], ["cs"]),
                 helper.make_node("ReduceSum", ["i"], ["rs"], keepdims=0),
                 helper.make_node("TopK", ["a", "k"], ["ta", "aa"])]
        inits = [numpy_helper.from_array(np.array(v, t), n) for n, v, t in (
            ("e", 2, np.int64), ("x0", 2.0, np.float32), ("zero", 0, np.int64), ("k", [3], np.int64))]
        I64, I32, U8 = TensorProto.INT64, TensorProto.INT32, TensorProto.UINT8
        data = _model(nodes, [_vi("x", [2, 3, 4]), _vi("a", [6], I64), _vi("b", [6], I64), _vi("i", [4], I32)],
                      [_vi("f", None), _vi("f3", None), _vi("d", None, I64), _vi("p", None), _vi("pi", None, I32),
                       _vi("cs", None, I32), _vi("rs", None, I32),
                       _vi("ta", None, I64), _vi("aa", None, I64)], inits)
        feeds = [f32(2, 3, 4), np.array([big, -big, 7, -7, np.iinfo(np.int64).min, 7]), np.array([1, 3, -2, 2, 5, 3]),
                 np.array([1, -2, 3, 4], np.int32)]
        imp = _compare_with_ort(data, feeds)
        assert int(imp(*feeds)[2].numpy()[0]) == big
        for got, want in zip(ax.onnx.load_session(data).run(*feeds), _ort_run(data, feeds)):
            assert got.dtype == want.dtype
            np.testing.assert_allclose(got, want, rtol=1e-5)
        # against known values: the ONNX Runtimes for Python 3.9 and 3.10 have no TopK for uint8
        data = _model([helper.make_node("TopK", ["u", "k"], ["top", "at"])], [_vi("u", [5], U8)],
                      [_vi("top", None, U8), _vi("at", None, I64)], inits[-1:])
        for run in (lambda u: [t.numpy() for t in ax.onnx.load(data)(u)], ax.onnx.load_session(data).run):
            top, at = run(np.array([0, 3, 255, 3, 7], np.uint8))
            assert top.dtype == np.uint8 and top.tolist() == [255, 7, 3] and at.tolist() == [2, 4, 1]

    def test_training_mode_dropout_is_refused(self):
        inits = [numpy_helper.from_array(np.array(0.5, np.float32), "r"), numpy_helper.from_array(np.array(True), "t")]
        data = _model([helper.make_node("Dropout", ["x", "r", "t"], ["y"])], [_vi("x", [4])], [_vi("y", [4])], inits)
        with pytest.raises(OnnxImportError, match="only inference mode"):
            ax.onnx.load(data)(f32(4))


@needs_ort
@pytest.mark.filterwarnings("ignore")  # inf and nan are part of the inputs
def test_official_operator_tests():
    """The reference tests of the ``onnx`` package for every operator we import: right, or refused with a reason."""
    from onnx.backend.test.case.node import collect_testcases

    supported, checked, wrong = set(ax.onnx.supported_onnx_ops()), 0, []
    # Values the test cannot hold us to: bfloat16 arrays need an extra package, random masks, float16 graphs spelled
    # out in single ops (their expected values were computed in float32), and features newer than opset 24.
    skip = ("bfloat16", "bf16", "training_dropout", "empty_set", "gemm_high_rank_transpose")
    old = "op_type" in inspect.signature(collect_testcases).parameters  # up to onnx 1.19: None means every operator
    for case in collect_testcases(*([None] if old else [])):
        graph = case.model.graph if case.kind == "node" and case.model is not None else None
        if graph is None or not {n.op_type for n in graph.node} <= supported or any(k in case.name for k in skip) or (
                "float16" in case.name or "fp16" in case.name) and "expanded" in case.name:
            continue
        for inputs, outputs in case.data_sets:
            if any(isinstance(v, (list, dict)) or np.asarray(v).dtype.kind not in "biufc" for v in (*inputs, *outputs)):
                continue
            try:
                got = ax.onnx.load(case.model.SerializeToString())(*[np.asarray(v) for v in inputs])
            except OnnxImportError:
                continue
            checked += 1
            got = [g.numpy() for g in (got if isinstance(got, tuple) else (got,))]
            for g, w in zip(got, map(np.asarray, outputs)):
                if (g.shape, g.dtype) != (w.shape, w.dtype) or not np.allclose(g, w, 1e-3, 1e-5, equal_nan=True):
                    wrong.append(case.name)
    assert not wrong and checked > 800


def test_damaged_files_raise_value_error(tmp_path):
    import random

    data = ax.onnx.export(nn.Sequential(nn.Conv2d(1, 2, 3), nn.Flatten(), nn.Linear(8, 3)), f32(1, 1, 4, 4))
    path = tmp_path / "m.onnx"
    for damaged in (b"", b"\x08", data[:50], data[: len(data) // 2], data[:-1], b"PK\x03\x04 not onnx"):
        path.write_bytes(damaged)
        with pytest.raises((ValueError, OnnxImportError)):
            ax.onnx.load(path)
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="m.onnx: not a valid ONNX file"):
        ax.onnx.load(path)
    rnd = random.Random(0)
    for _ in range(600):  # one flipped bit: loads (e.g. another weight) or says what is wrong
        flipped = bytearray(data)
        flipped[rnd.randrange(len(data))] ^= 1 << rnd.randrange(8)
        try:
            ax.onnx.load(bytes(flipped))
        except (ValueError, OnnxImportError):
            pass
        except TypeError as e:
            assert "tensor" in str(e)


@pytest.mark.parametrize("entry", [
    {"offset": -8, "length": 8}, {"offset": 16, "length": -1}, {"offset": 20, "length": 8},
    {"offset": 0, "length": 1 << 60},
])
def test_external_data_outside_of_the_file(tmp_path, entry):
    """A negative length read the rest of the file, a huge one allocated it before reading."""
    (tmp_path / "w.bin").write_bytes(f32(6).tobytes())
    info = [{"key": k, "value": str(v)} for k, v in {"location": "w.bin", **entry}.items()]
    weight = {"name": "w", "dims": [2], "data_type": 1, "data_location": 1, "external_data": info}
    with pytest.raises(ValueError, match="outside of"):
        _proto.tensor_to_numpy(weight, str(tmp_path))


@needs_ort
def test_last_position_of_a_dynamic_sequence():
    """x[:, x.shape[1] - 1], the usual way to take the last token, failed to export with a dynamic sequence length."""
    for fn in (lambda x: (x * 2)[:, x.shape[1] - 1], lambda x: (x * 2)[:, x.shape[1] - 2:, 1],
               lambda x: x + ax.full((x.shape[0], 1, 4), x.shape[1], dtype=np.float32)):
        data = ax.onnx.export(fn, f32(2, 5, 4), dynamic_axes={0: {0: "batch", 1: "seq"}})
        for shape in ((2, 5, 4), (3, 7, 4), (1, 2, 4)):
            x = f32(*shape)
            want = fn(ax.tensor(x)).numpy()
            np.testing.assert_allclose(_ort_run(data, [x])[0], want, rtol=1e-6)
            np.testing.assert_allclose(ax.onnx.load(data)(x).numpy(), want, rtol=1e-6)


@needs_ort
def test_ort_reads_every_exported_example_model(tmp_path):
    """The `examples/15` workflow end to end: train-free model, int8, ONNX, ORT, Axyvora session."""
    model = nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(4 * 3 * 3, 10))
    qmodel = quantize_dynamic(model, layer_types=[nn.Linear, nn.Conv2d])
    path = str(tmp_path / "digits.onnx")
    ax.onnx.export(qmodel, f32(1, 1, 8, 8), path, dynamic_batch=True)
    x = f32(16, 1, 8, 8)
    ref = _eager(qmodel, (x,))[0]
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(sess.run(None, {"input": x})[0], ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ax.load_model(path).run(x), ref, rtol=1e-5, atol=1e-5)


def test_onnx_namespace_is_lazy():
    import subprocess
    import sys

    code = ("import sys, axyvora; print('axyvora.onnx' in sys.modules); axyvora.onnx; "
            "print('axyvora.onnx' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "True"]


def test_export_writes_file_atomically(tmp_path):
    path = tmp_path / "sub" / "m.onnx"
    data = ax.onnx.export(nn.Linear(2, 2), f32(1, 2), str(path))
    assert path.read_bytes() == data
    assert not any(p.name.endswith(".part") for p in (tmp_path / "sub").iterdir())
    assert io.BytesIO(data).read(1)  # non-empty


def test_determinant_and_dynamic_identity():
    _roundtrip(lambda a: ax.linalg.det(a), f32(3, 3, 3), f32(5, 3, 3), dynamic_batch=True, rtol=1e-4, atol=1e-5)
    _roundtrip(lambda x: x @ ax.eye(x.shape[1], x.shape[1], dtype=np.float32) + ax.eye(x.shape[0], x.shape[1], 1),
               f32(4, 4), f32(4, 7), dynamic_axes={0: {1: "n"}})
