"""deploy.to_javascript: dependency-free JavaScript modules, checked against the model in Node."""

import copy
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import _chain, _javascript
from axyvora._chain import ChainError

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="needs node to run the generated module")
X = np.random.default_rng(0).normal(size=(7, 6)).astype(np.float32)

RUNNER = """
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
const [path, inputs, kind] = process.argv.slice(2);
// import() takes a URL: a bare Windows path (C:\\...) is not one
const mod = kind === "cjs" ? createRequire(import.meta.url)(path) : await import(pathToFileURL(path).href);
const x = JSON.parse(readFileSync(inputs, "utf8"));
let out;
try {
  const arr = kind === "f32" ? Float32Array.from(x.flat(Infinity)) : x;
  const before = kind === "f32" ? Float32Array.from(arr) : null;
  const y = Array.from(mod.predict(arr));
  const again = Array.from(mod.predict(arr));
  const first = Array.from(mod.predict(Array.from(arr.flat ? arr.flat(Infinity) : arr).slice(0, mod.INPUT_SIZE)));
  out = {y, size: [mod.INPUT_SIZE, mod.OUTPUT_SIZE], q: mod.QUANTIZED, shape: mod.INPUT_SHAPE, oshape: mod.OUTPUT_SHAPE,
         repeat: again.every((v, i) => Object.is(v, y[i])), first: first.every((v, i) => Object.is(v, y[i])),
         unchanged: before === null ? null : before.every((v, i) => Object.is(v, arr[i]))};
} catch (e) { out = {error: e.name + ": " + e.message}; }
console.log(JSON.stringify(out));
"""


def _run_js(tmp_path, source, x, kind="esm"):
    ext = ".cjs" if kind == "cjs" else ".mjs"
    mod = tmp_path / f"model{ext}"
    mod.write_text(source)
    (tmp_path / "runner.mjs").write_text(RUNNER)
    (tmp_path / "x.json").write_text(json.dumps(x.tolist() if isinstance(x, np.ndarray) else x))
    proc = subprocess.run([NODE, str(tmp_path / "runner.mjs"), str(mod), str(tmp_path / "x.json"), kind],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _check(tmp_path, model, x, rtol=1e-4, atol=1e-5, **kw):
    """Export, run in Node, compare with the model; also: repeat calls and batch 1 agree."""
    model.eval()
    out = _run_js(tmp_path, ax.deploy.to_javascript(model, x[:2], **kw), x)
    assert "error" not in out, out["error"]
    ref = model(ax.tensor(x)).numpy()
    np.testing.assert_allclose(np.array(out["y"]).reshape(ref.shape), ref, rtol=rtol, atol=atol)
    assert out["repeat"] and out["first"]
    assert out["oshape"] == list(ref.shape[1:])
    return out


def _spec(source):
    return json.loads(re.search(r"const SPEC = (.*);\n", source).group(1))


def _data_len(source):
    return len(re.search(r'const DATA = "([^"]*)";', source).group(1))


def _mlp(act):
    ax.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 16), act, nn.Linear(16, 9), nn.ReLU(), nn.Linear(9, 3)).eval()


ACTS = [nn.ReLU(), nn.LeakyReLU(0.2), nn.Tanh(), nn.Sigmoid(), nn.SiLU(), nn.GELU(), nn.GELU(approximate="tanh")]


# --------------------------------------------------------------------------- #
# MLPs
# --------------------------------------------------------------------------- #
@needs_node
@pytest.mark.parametrize("act", ACTS, ids=lambda a: type(a).__name__ + getattr(a, "approximate", ""))
def test_every_activation_matches_the_model(tmp_path, act):
    model = _mlp(act)
    out = _run_js(tmp_path, ax.deploy.to_javascript(model, X[:1]), X)
    ref = model(ax.tensor(X)).numpy()
    np.testing.assert_allclose(np.array(out["y"]).reshape(ref.shape), ref, rtol=1e-5, atol=1e-6)
    assert out["size"] == [6, 3] and out["q"] is False


@needs_node
def test_softmax_flatten_axm_file_and_commonjs(tmp_path):
    ax.manual_seed(1)
    model = nn.Sequential(nn.Flatten(), nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 4), nn.Softmax(dim=-1)).eval()
    x = X.reshape(7, 2, 3)
    path = str(tmp_path / "m.axm")
    ax.export(model, x[:1], dynamic_batch=True).save(path)
    ref = model(ax.tensor(x)).numpy()
    out = _run_js(tmp_path, ax.deploy.to_javascript(path, path=str(tmp_path / "m.mjs")), x)  # from an .axm file
    assert out["shape"] == [2, 3] and out["oshape"] == [4]
    y = np.array(out["y"]).reshape(ref.shape)
    np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(y.sum(axis=1), 1.0, rtol=1e-6)
    assert (tmp_path / "m.mjs").read_text().endswith(
        "export { predict, INPUT_SHAPE, INPUT_SIZE, OUTPUT_SHAPE, OUTPUT_SIZE, QUANTIZED };\n")
    cjs = _run_js(tmp_path, ax.deploy.to_javascript(path, module="cjs"), x.reshape(7, 6), kind="cjs")
    np.testing.assert_allclose(np.array(cjs["y"]).reshape(ref.shape), ref, rtol=1e-5, atol=1e-6)


@needs_node
def test_int8_matches_its_dequantized_reference_and_is_smaller(tmp_path):
    ax.manual_seed(2)
    model = nn.Sequential(nn.Linear(6, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 3)).eval()
    f32 = ax.deploy.to_javascript(model, X[:1])
    q = ax.deploy.to_javascript(model, X[:1], quantize="int8")
    assert len(q) < 0.45 * len(f32)
    out = _run_js(tmp_path, q, X)
    ref = _chain.run(_chain.dequantized(_chain.lower(model, X[:1])), X)
    np.testing.assert_allclose(np.array(out["y"]).reshape(ref.shape), ref, rtol=1e-5, atol=1e-5)
    full = model(ax.tensor(X)).numpy()
    assert np.abs(np.array(out["y"]).reshape(full.shape) - full).max() < 0.05 * np.abs(full).max()
    assert out["q"] is True


@needs_node
def test_inputs_as_rows_and_bad_lengths(tmp_path):
    model = _mlp(nn.ReLU())
    source = ax.deploy.to_javascript(model, X[:1])
    rows = _run_js(tmp_path, source, X.tolist())  # an array of rows
    ref = model(ax.tensor(X)).numpy()
    np.testing.assert_allclose(np.array(rows["y"]).reshape(ref.shape), ref, rtol=1e-5, atol=1e-6)
    bad = _run_js(tmp_path, source, [1.0] * 7)
    assert bad["error"].startswith("RangeError") and "multiple of 6" in bad["error"]


def test_the_module_is_self_contained(tmp_path):
    source = ax.deploy.to_javascript(_mlp(nn.ReLU()), X[:1], str(tmp_path / "model.mjs"), name="scorer")
    assert source.startswith("// scorer: generated by Axyvora ML")
    assert "import " not in source and "require(" not in source and "fetch(" not in source
    assert "eval(" not in source and "new Function" not in source  # runs under a strict Content-Security-Policy
    assert os.path.getsize(tmp_path / "model.mjs") == len(source.encode())


# --------------------------------------------------------------------------- #
# convolutional networks
# --------------------------------------------------------------------------- #
class _SEBlock(nn.Module):
    """MobileNet-style: depthwise conv, squeeze-and-excitation, hardswish, residual."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.dw = nn.Conv2d(8, 8, 3, padding=1, groups=8)
        self.fc1, self.fc2 = nn.Conv2d(8, 2, 1), nn.Conv2d(2, 8, 1)
        self.act = nn.Hardswish()
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        y = self.act(self.bn(self.conv(x)))
        z = self.dw(y)
        s = self.fc2(self.fc1(z.mean(axis=(2, 3), keepdims=True)).relu()).sigmoid()
        return self.head((z * s + y).mean(axis=(2, 3)))


class _DenseUNet(nn.Module):
    """Concatenated skips, padding, transposed convolution, nearest / bilinear upsampling, pixel shuffle."""

    def __init__(self):
        super().__init__()
        self.down = nn.Conv2d(3, 4, 3, stride=2, padding=1)
        self.mid = nn.Conv2d(7, 4, 1)
        self.up = nn.ConvTranspose2d(4, 4, 2, stride=2)
        self.near, self.bil = nn.Upsample(scale_factor=2), nn.Upsample(scale_factor=2, mode="bilinear")
        self.shuffle = nn.PixelShuffle(2)
        self.out = nn.Conv2d(9, 2, 3, padding=1)

    def forward(self, x):
        d = self.down(x).relu()                                   # (B, 4, 6, 6)
        m = self.mid(ax.concatenate([d, F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0))[:, :3]], axis=1))
        u = self.up(m)                                            # (B, 4, 12, 12)
        v = self.shuffle(self.near(d))                            # (B, 1, 24, 24)
        w = self.bil(d)[:, :, :, :]                                # (B, 4, 12, 12)
        return self.out(ax.concatenate([u, w, F.pad(v[:, :, ::2, ::2], (0, 0, 0, 0))], axis=1))


CNNS = {
    "conv-bn-pool": lambda: nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 4, 3, stride=2, groups=4, dilation=1), nn.AvgPool2d(2), nn.Flatten(), nn.Linear(4, 5),
        nn.Softmax(-1)),
    "dilated-relu6-global": lambda: nn.Sequential(
        nn.Conv2d(3, 6, 3, dilation=2), nn.ReLU6(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(6, 2)),
    "padded-pools-adaptive": lambda: nn.Sequential(
        nn.MaxPool2d(3, stride=2, padding=1), nn.AvgPool2d(3, stride=1, padding=1), nn.Conv2d(3, 4, 1),
        nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(16, 3)),
    "norms": lambda: nn.Sequential(nn.Conv2d(3, 4, 1), nn.GroupNorm(2, 4), nn.InstanceNorm2d(4), nn.Flatten(),
                                   nn.LayerNorm(4 * 144)),
    "global-pools": lambda: nn.Sequential(nn.Conv2d(3, 6, 1), nn.Hardswish(), nn.GlobalAvgPool2d(), nn.Linear(6, 2)),
    "se-residual": _SEBlock,
    "dense-unet": _DenseUNet,
}


@needs_node
@pytest.mark.parametrize("name", list(CNNS))
def test_cnns_match_the_model(tmp_path, name):
    ax.manual_seed(3)
    x = np.random.default_rng(3).normal(size=(5, 3, 12, 12)).astype(np.float32)
    _check(tmp_path, CNNS[name](), x)


@needs_node
def test_conv1d_sequence_model(tmp_path):
    ax.manual_seed(4)
    model = nn.Sequential(nn.Conv1d(4, 6, 5, padding=2), nn.BatchNorm1d(6), nn.ELU(), nn.MaxPool1d(2),
                          nn.AvgPool1d(2), nn.Flatten(), nn.Linear(30, 3))
    x = np.random.default_rng(4).normal(size=(5, 4, 20)).astype(np.float32)
    _check(tmp_path, model, x)
    _check(tmp_path, nn.Sequential(nn.Conv1d(4, 6, 3, stride=2), nn.AdaptiveAvgPool1d(2), nn.Flatten()), x)


@needs_node
def test_int8_cnn_matches_its_dequantized_reference(tmp_path):
    ax.manual_seed(5)
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, groups=2), nn.ReLU(),
                          nn.ConvTranspose2d(8, 4, 2, stride=2), nn.Flatten(), nn.Linear(4 * 20 * 20, 5)).eval()
    x = np.random.default_rng(5).normal(size=(4, 3, 12, 12)).astype(np.float32)
    ref_model = copy.deepcopy(model)
    state = {}
    for key, value in ref_model.state_dict().items():  # what int8 weights compute: per-output-row round trip
        w = np.asarray(value.numpy() if hasattr(value, "numpy") else value)
        if key.endswith("weight") and w.ndim >= 2:
            q, s = _chain.quantize_rows(w.reshape(w.shape[0], -1))
            w = (q.astype(np.float32) * s[:, None]).reshape(w.shape)
        state[key] = w
    ref_model.load_state_dict(state)
    source = ax.deploy.to_javascript(model, x[:1], quantize="int8")
    assert _data_len(source) < 0.3 * _data_len(ax.deploy.to_javascript(model, x[:1]))  # int8 + per-row scales
    out = _run_js(tmp_path, source, x)
    ref = ref_model(ax.tensor(x)).numpy()
    np.testing.assert_allclose(np.array(out["y"]).reshape(ref.shape), ref, rtol=1e-4, atol=1e-5)
    assert out["q"] is True


# --------------------------------------------------------------------------- #
# sequence models
# --------------------------------------------------------------------------- #
class _Last(nn.Module):
    def __init__(self, rnn):
        super().__init__()
        self.rnn, self.fc = rnn, nn.Linear(5, 2)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])


class _TextClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.enc = nn.Embedding(20, 8), nn.TransformerEncoderLayer(8, 2, 16, batch_first=True)
        self.fc = nn.Linear(8, 3)

    def forward(self, ids):
        return self.fc(self.enc(self.emb(ids)).mean(axis=1)).log_softmax(axis=-1)


class _Attention(nn.Module):
    def __init__(self, kv_heads, mask=None):
        super().__init__()
        self.q, self.kv = nn.Linear(8, 8), nn.Linear(8, 2 * kv_heads)
        self.kv_heads, self.mask = kv_heads, mask

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q(x).reshape(b, t, 4, 2).transpose(0, 2, 1, 3)
        k = self.kv(x).reshape(b, t, self.kv_heads, 2).transpose(0, 2, 1, 3)
        mask = None if self.mask is None else ax.tensor(self.mask)
        y = F.scaled_dot_product_attention(q, k, k * 0.5, attn_mask=mask, is_causal=mask is None)
        return y.transpose(0, 2, 1, 3).reshape(b, t, 8)


SEQUENCE = {
    "lstm": lambda: _Last(nn.LSTM(3, 5, batch_first=True)),
    "gru": lambda: _Last(nn.GRU(3, 5, batch_first=True)),
    "encoder": lambda: nn.TransformerEncoderLayer(3, 1, 8, batch_first=True),
    "causal-attention": lambda: nn.Sequential(nn.Linear(3, 8), _Attention(4)),
    "grouped-query-attention": lambda: nn.Sequential(nn.Linear(3, 8), _Attention(2)),
    "bool-mask-attention": lambda: nn.Sequential(nn.Linear(3, 8), _Attention(4, np.tri(4, k=1).astype(bool))),
    "additive-mask-attention": lambda: nn.Sequential(
        nn.Linear(3, 8), _Attention(4, np.random.default_rng(6).normal(size=(4, 4)).astype(np.float32))),
    "rmsnorm-mlp": lambda: nn.Sequential(nn.Linear(3, 8), nn.RMSNorm(8), nn.SiLU(), nn.Linear(8, 2)),
}


@needs_node
@pytest.mark.parametrize("name", list(SEQUENCE))
def test_sequence_models_match_the_model(tmp_path, name):
    ax.manual_seed(6)
    _check(tmp_path, SEQUENCE[name](), np.random.default_rng(6).normal(size=(5, 4, 3)).astype(np.float32))


@needs_node
def test_embedding_transformer_text_classifier(tmp_path):
    ax.manual_seed(7)
    ids = np.random.default_rng(7).integers(0, 20, size=(5, 6))
    out = _check(tmp_path, _TextClassifier(), ids)
    bad = _run_js(tmp_path, ax.deploy.to_javascript(_TextClassifier().eval(), ids[:2]), [[25] * 6])
    assert bad["error"].startswith("RangeError") and "20-row table" in bad["error"]
    bad = _run_js(tmp_path, ax.deploy.to_javascript(_TextClassifier().eval(), ids[:2]), [[-1] * 6])
    assert bad["error"].startswith("RangeError") and "index -1 is not a row" in bad["error"]
    assert out["shape"] == [6]


# --------------------------------------------------------------------------- #
# elementwise ops, data movement, memory
# --------------------------------------------------------------------------- #
class _Mixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)
        self.w = ax.tensor(np.random.default_rng(8).normal(size=(12, 5)).astype(np.float32))

    def forward(self, x):                                   # x: (B, 4, 8)
        h = self.lin(x)
        z = ax.flip(h, axis=-1).transpose(0, 2, 1)          # (B, 8, 4)
        z = z @ z.transpose(0, 2, 1)                        # stacked matmul of runtime values
        z = ax.where(z > 0, z, z * 0.5).cumsum(axis=1).softmax(axis=1) * 10  # softmax over a middle axis
        z = F.pad(z, (1, 1)).reshape(z.shape[0], -1)       # (B, 80)
        s = ax.concatenate([z.max(axis=1, keepdims=True), z.std(axis=1, keepdims=True), z[:, ::7]], axis=1)
        return (s[:, :12] @ self.w).clip(-3.0, 3.0) + ax.abs(s[:, :5]).sqrt()


@needs_node
def test_elementwise_and_data_movement(tmp_path):
    ax.manual_seed(8)
    x = np.random.default_rng(8).normal(size=(5, 4, 8)).astype(np.float32)
    _check(tmp_path, _Mixed(), x)
    acts = nn.Sequential(nn.Linear(8, 8), nn.Hardtanh(), nn.PReLU(), nn.Softplus(), nn.CELU(), nn.GLU())
    _check(tmp_path, acts, x)


ALL_ACTIVATIONS = ["CELU", "ELU", "GELU", "GLU", "Hardsigmoid", "Hardswish", "Hardtanh", "LeakyReLU", "LogSigmoid",
                   "LogSoftmax", "Mish", "PReLU", "ReLU", "ReLU6", "SELU", "SiLU", "Sigmoid", "Softmax", "Softmin",
                   "Softplus", "Softsign", "Swish", "Tanh"]


@needs_node
@pytest.mark.parametrize("name", ALL_ACTIVATIONS + ["Threshold"])
def test_every_activation_module(tmp_path, name):
    act = nn.Threshold(0.1, 20.0) if name == "Threshold" else getattr(nn, name)()
    ax.manual_seed(13)
    x = 3 * np.random.default_rng(13).normal(size=(5, 3, 8)).astype(np.float32)
    _check(tmp_path, nn.Sequential(nn.Linear(8, 8), act), x)


class _Math(nn.Module):
    """Unary, binary, comparison, reduction and cast ops, each on inputs inside its domain."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(6, 6)

    def forward(self, x):                                       # (B, 6)
        h = self.lin(x)
        p = ax.abs(h) + 0.5                                     # positive
        u = h.tanh() * 0.9                                      # inside (-1, 1)
        unary = [ax.exp(u), ax.log(p), ax.log1p(p), ax.expm1(u), ax.sin(h), ax.cos(h), ax.tan(u), ax.arctan(h),
                 ax.sign(h), ax.floor(h * 3), ax.ceil(h * 3), ax.round(ax.floor(h * 4) + 0.5),  # halves: to even
                 1.0 / p, ax.erf(h), p ** 1.5, -h, ax.square(h), ax.rsqrt(p), ax.maximum(h, u), ax.minimum(h, 0.25),
                 h // 0.3, h % 0.7, p ** u,
                 ax.where(h > u, 1.0, -1.0) * (h >= 0) + (h < -0.5) - (h <= u) * 2 + (h == h) - (h != 0)]
        reduce = [h.sum(axis=1, keepdims=True), h.prod(axis=1, keepdims=True), h.min(axis=1, keepdims=True),
                  ax.logsumexp(h, axis=1, keepdims=True), h.var(axis=1, keepdims=True),
                  h.argmin(axis=1, keepdims=True).astype(np.float32), (h > 0).any(axis=1, keepdims=True) * 1.0,
                  (p > 0).all(axis=1, keepdims=True) * 1.0, (h * 2).astype(np.int32).astype(np.float32)]
        return ax.concatenate(unary + reduce, axis=1)


@needs_node
def test_math_reductions_and_casts(tmp_path):
    ax.manual_seed(14)
    _check(tmp_path, _Math(), np.random.default_rng(14).normal(size=(5, 6)).astype(np.float32))
    tiled = nn.Sequential(nn.Conv1d(2, 3, 3), nn.ConvTranspose1d(3, 2, 3, stride=2, padding=1))
    _check(tmp_path, tiled, np.random.default_rng(15).normal(size=(5, 2, 9)).astype(np.float32))

    class Tile(nn.Module):
        def forward(self, x):
            return ax.tile(x, (1, 2, 3)) + ax.repeat(ax.repeat(x, 2, axis=1), 3, axis=2)  # (B, 4, 9)

    _check(tmp_path, Tile(), np.random.default_rng(16).normal(size=(5, 2, 3)).astype(np.float32))


@needs_node
def test_argmax_output(tmp_path):
    class Classify(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(6, 4)

        def forward(self, x):
            return self.fc(x).argmax(axis=-1)

    ax.manual_seed(9)
    out = _check(tmp_path, Classify(), X)
    assert all(float(v).is_integer() for v in out["y"]) and out["oshape"] == []


@needs_node
def test_input_is_not_overwritten_and_dead_buffers_are_reused(tmp_path):
    ax.manual_seed(10)
    model = nn.Sequential(nn.ReLU(), nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 2)).eval()
    source = ax.deploy.to_javascript(model, X[:2])
    out = _run_js(tmp_path, source, X, kind="f32")  # a Float32Array is used as is, without a copy
    assert out["unchanged"] is True
    ref = model(ax.tensor(X)).numpy()
    np.testing.assert_allclose(np.array(out["y"]).reshape(ref.shape), ref, rtol=1e-5, atol=1e-6)
    spec = _spec(source)
    assert spec[0]["op"] == "un" and "ip" not in spec[0]  # the first ReLU reads the caller's array
    assert sum("ip" in e for e in spec) == 2  # GELU and Tanh overwrite the dense outputs they consume
    assert all("fr" in e for e in spec[:-1])  # every intermediate buffer is released after its last read


@needs_node
@pytest.mark.parametrize("batch", [1, 4])
def test_static_batch_programs_run_any_batch(tmp_path, batch):
    ax.manual_seed(11)
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                          nn.Linear(4 * 36, 3)).eval()
    x = np.random.default_rng(11).normal(size=(5, 3, 12, 12)).astype(np.float32)
    out = _run_js(tmp_path, ax.deploy.to_javascript(ax.export(model, x[:batch])), x)
    np.testing.assert_allclose(np.array(out["y"]).reshape(5, 3), model(ax.tensor(x)).numpy(), rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------- #
# refusals
# --------------------------------------------------------------------------- #
class _Apply(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn, self.fc = fn, nn.Linear(8, 8)

    def forward(self, x):
        return self.fn(self.fc(x))


class _TwoInputs(nn.Module):
    def forward(self, a, b):
        return a + b


@pytest.mark.parametrize("fn, match", [
    (lambda h: h - h.mean(axis=0), "Mean over the batch axis"),
    (lambda h: h.softmax(axis=0), "Softmax over the batch axis"),
    (lambda h: ax.concatenate([h, h], axis=0), "Concatenate along the batch axis"),
    (lambda h: h.reshape(-1), "merges the batch axis"),
    (lambda h: h.transpose(1, 0, 2), "batch on its first axis"),
    (lambda h: h[0], "mixes the samples"),
    (lambda h: h + ax.randn(*h.shape), "random ops"),
    (lambda h: h.transpose(1, 2, 0) @ h.transpose(1, 0, 2), "MatMul of two runtime values"),
    (lambda h: ax.linalg.det(h[:, :4, :4]), "not supported"),
    (lambda h: F.scaled_dot_product_attention(h, h, h, attn_mask=h[:, :, :6] > 0), "runtime mask"),
], ids=["mean-batch", "softmax-batch", "concat-batch", "flatten-batch", "batch-not-first", "index-batch", "random",
        "bmm-batch", "unsupported-op", "runtime-mask"])
def test_ops_that_mix_samples_or_are_unknown_are_refused(fn, match):
    x = np.random.default_rng(12).normal(size=(3, 6, 8)).astype(np.float32)
    with pytest.raises(ChainError, match=match):
        ax.deploy.to_javascript(_Apply(fn), x)


def test_bad_arguments_are_refused():
    with pytest.raises(ChainError, match="one input"):
        ax.deploy.to_javascript(_TwoInputs(), (X[:2], X[:2]))
    with pytest.raises(ChainError, match="example_inputs"):
        ax.deploy.to_javascript(_mlp(nn.ReLU()))
    with pytest.raises(ValueError, match="quantize"):
        ax.deploy.to_javascript(_mlp(nn.ReLU()), X[:1], quantize="int4")
    with pytest.raises(ValueError, match="module"):
        ax.deploy.to_javascript(_mlp(nn.ReLU()), X[:1], module="umd")


# --------------------------------------------------------------------------- #
# the lowering's index maps (no node needed)
# --------------------------------------------------------------------------- #
def test_index_maps_are_recognised_as_views_scatters_or_left_explicit():
    base = np.arange(24).reshape(2, 3, 4)
    for moved in (base.transpose(2, 0, 1), base[:, ::-1, 1:3], np.repeat(base, 2, axis=2), np.tile(base, (1, 2, 1)),
                  np.broadcast_to(base[:, :1], (2, 5, 4))):
        shape, strides, off = _javascript._fit_view(np.ascontiguousarray(moved))
        assert np.array_equal(_javascript._positions(shape, strides, off), moved.reshape(-1))
    assert _javascript._fit_view(np.array([0, 2, 1, 3, 5, 4])) is None  # a shuffle is not a strided view
    padded = np.pad(base + 1, ((0, 0), (1, 0), (2, 1))) - 1  # -1 marks the fill value
    strides, off = _javascript._fit_scatter(padded.reshape(-1), (2, 3, 4))
    assert np.array_equal(_javascript._positions((2, 3, 4), strides, off), np.nonzero(padded.reshape(-1) >= 0)[0])
    assert _javascript._fit_scatter(np.array([0, -1, 0]), (1,)) is None  # a source element used twice
