"""The JavaScript client (``axyvora.serving.javascript_client``) against a live ModelServer, run in Node.

Also covers the server features it relies on: CORS for browser pages, and keep-alive connections that stay
in sync when the server answers without reading the request body.
"""

import http.client
import json
import logging
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import threading
import time

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora.cli import main as cli_main
from axyvora.serving import APIKeyAuth, ModelServer, ServedModel, javascript_client

NODE = shutil.which("node")


def _node_major() -> int:
    if NODE is None:
        return 0
    out = subprocess.run([NODE, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    return int(out.lstrip("v").split(".")[0] or 0)


needs_node = pytest.mark.skipif(_node_major() < 18, reason="needs Node 18+ (global fetch)")

PK, AK = "predict-key-1", "admin-key-123"
ORIGIN = "https://app.example"
X = np.random.default_rng(0).standard_normal((2, 4)).astype(np.float32)

# Node side: the test's body runs with `lib` (the client module), `cfg`, `out` (printed as JSON), `failure(p)`
# (the error a promise rejects with) and `recordingFetch` / `sent` / `header(i)` (requests the client made).
HARNESS = r"""
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
const [modulePath, kind, cfgJson] = process.argv.slice(2);
const lib = kind === "cjs" ? createRequire(import.meta.url)(modulePath) : await import(pathToFileURL(modulePath).href);
const { ModelClient, ServerError, tensor, toNested } = lib;
const cfg = JSON.parse(cfgJson);
const out = {};
const sent = [];
const recordingFetch = async (url, init) => {
  sent.push({ url, method: init.method, headers: init.headers, body: init.body });
  return fetch(url, init);
};
const header = (i) => {
  const s = sent[i];
  if (typeof s.body === "string") return JSON.parse(s.body);
  const n = Number(s.headers["Inference-Header-Content-Length"]);
  return JSON.parse(new TextDecoder().decode(s.body.subarray(0, n)));
};
const failure = async (p) => {
  try {
    await p;
    return null;
  } catch (e) {
    return { name: e.name, status: e.status ?? null, message: e.message, requestId: e.requestId ?? null,
      isServerError: e instanceof ServerError };
  }
};
// ---- test body ----
__BODY__
// ----
const number = (x) => (typeof x === "bigint" ? `${x}n` : Object.is(x, -0) ? "-0"
  : typeof x === "number" && !Number.isFinite(x) ? String(x) : x);
process.stdout.write(JSON.stringify(out, (k, v) => {
  if (ArrayBuffer.isView(v)) return { typed: v.constructor.name, values: Array.from(v, number) };
  return typeof v === "bigint" || typeof v === "number" ? number(v) : v;
}));
"""

_TYPED = {"Float32Array": np.float32, "Float64Array": np.float64, "Int8Array": np.int8, "Uint8Array": np.uint8,
          "Int16Array": np.int16, "Uint16Array": np.uint16, "Int32Array": np.int32, "Uint32Array": np.uint32,
          "BigInt64Array": np.int64, "BigUint64Array": np.uint64}


def _value(v):
    if isinstance(v, list):
        return [_value(x) for x in v]
    if isinstance(v, str):
        if v.endswith("n") and v[:-1].lstrip("-").isdigit():
            return int(v[:-1])
        if v in ("NaN", "Infinity", "-Infinity", "-0"):
            return float(v.replace("Infinity", "inf"))
    return v


def _decode(obj):
    if set(obj) == {"typed", "values"}:
        return np.array([_value(v) for v in obj["values"]], dtype=_TYPED[obj["typed"]])
    return {k: _value(v) for k, v in obj.items()}


def _run(tmp_path, body, cfg, kind="esm"):
    mod = tmp_path / ("client.cjs" if kind == "cjs" else "client.mjs")
    javascript_client(mod, module=kind)
    script = tmp_path / "run.mjs"
    script.write_text(HARNESS.replace("__BODY__", body), encoding="utf-8")
    r = subprocess.run([NODE, str(script), str(mod), kind, json.dumps(cfg)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout, object_hook=_decode)


def _mlp(seed):
    ax.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()


def _expected(m, x=X):
    with ax.no_grad():
        return m(ax.tensor(x)).numpy()


def _half_bits(v: float) -> int:
    """IEEE half bits of a double, rounded once to nearest even (CPython's struct 'e' format)."""
    try:
        return struct.unpack("<H", struct.pack("<e", v))[0]
    except OverflowError:
        return 0xFC00 if v < 0 else 0x7C00


def _half_model(feed):
    x = np.asarray(feed["x"], np.float64).ravel()
    exact = np.array([_half_bits(v) for v in x], np.uint16).view(np.float16)
    return {"h": exact, "got": np.ascontiguousarray(feed["h"]).view(np.uint16)}


def _slow(feed):
    time.sleep(1.0)
    return {"y": np.asarray(feed["x"])}


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    d = tmp_path_factory.mktemp("jsclient")
    mlps, paths = {}, {}
    for v in (1, 2):
        mlps[v] = _mlp(v)
        paths[v] = str(d / f"clf{v}.axm")
        ax.export(mlps[v], X[:1], paths[v], dynamic_batch=True)
    ax.manual_seed(3)
    emb = nn.Embedding(10, 3).eval()
    emb_path = str(d / "emb.axm")
    ax.export(emb, np.array([[1, 2, 3]], np.int64), emb_path, dynamic_batch=True)
    models = {
        "clf": {"1": paths[1], "2": paths[2]},
        "emb": emb_path,
        "echo": ServedModel("echo", dict, input_names=["x"]),
        "pair": ServedModel("pair", lambda f: {"s": np.asarray(f["a"]) + np.asarray(f["b"])}, input_names=["a", "b"]),
        "half": ServedModel("half", _half_model, input_names=["x", "h"]),
        "slow": ServedModel("slow", _slow, input_names=["x"]),
    }
    server = ModelServer(models, port=0, auth=APIKeyAuth({PK: ["predict"], AK: ["predict", "admin"]}),
                         cors_origins=[ORIGIN], access_log=False).start()
    yield server, mlps, emb, paths
    server.shutdown()


def _cfg(server, **extra):
    return {"url": server.url, "pk": PK, "ak": AK, "x": X.tolist(), **extra}


# --------------------------------------------------------------------------- #
# the client in Node
# --------------------------------------------------------------------------- #
@needs_node
def test_predict_versions_inputs_and_metadata(served, tmp_path):
    server, mlps, _, _ = served
    out = _run(tmp_path, r"""
const c = new ModelClient(cfg.url, { apiKey: cfg.pk });
out.health = await c.health();
out.ready = await c.ready();
out.models = (await c.models()).map((m) => m.name).sort();
const r = await c.predict("clf", cfg.x);
out.default = { y: r.outputs.output, version: r.modelVersion, rid: r.requestId, latency: typeof r.latencyMs,
  last: c.lastModelVersion };
out.pinned = (await c.predict("clf", cfg.x, { version: "1" })).outputs.output;
out.typedRows = (await c.predict("clf", cfg.x.map((row) => Float32Array.from(row)), { version: "1" })).outputs.output;
out.tensor = (await c.predict("clf", tensor(Float32Array.from(cfg.x.flat()), [2, 4]), { version: "1" })).outputs.output;
out.named = (await c.predict("pair", { a: [[1, 2]], b: [[10, 20]] })).outputs.s;
out.meta = (await c.metadata("clf", { version: "1" })).version;
out.defaultVersion = (await c.metadata("clf")).default_version;
out.myId = (await c.predict("clf", cfg.x, { requestId: "my-request-7" })).requestId;
""", _cfg(server))
    assert out["health"] is True and out["ready"] is True
    assert out["models"] == ["clf", "echo", "emb", "half", "pair", "slow"]
    d = out["default"]
    np.testing.assert_allclose(d["y"], _expected(mlps[2]), rtol=1e-5, atol=1e-6)
    assert d["version"] == d["last"] == "2" and d["latency"] == "number" and len(d["rid"]) >= 8
    for key in ("pinned", "typedRows", "tensor"):
        np.testing.assert_allclose(out[key], _expected(mlps[1]), rtol=1e-5, atol=1e-6)
    assert out["named"] == [[11, 22]]
    assert out["meta"] == "1" and out["defaultVersion"] == "2" and out["myId"] == "my-request-7"


@needs_node
def test_traffic_split_sticky_keys_and_concurrent_calls(served, tmp_path):
    server, mlps, _, _ = served
    out = _run(tmp_path, r"""
const admin = new ModelClient(cfg.url, { apiKey: cfg.ak });
await admin.setTraffic("clf", { 1: 0.5, 2: 0.5 });
try {
  const calls = Array.from({ length: 48 }, (_, i) => admin.predict("clf", cfg.x, { routingKey: `user-${i % 16}` }));
  out.calls = (await Promise.all(calls)).map((r, i) => [i % 16, r.modelVersion, r.outputs.output]);
} finally {
  await admin.setTraffic("clf", {});
}
out.afterReset = (await admin.predict("clf", cfg.x)).modelVersion;
""", _cfg(server))
    by_key = {}
    for key, version, y in out["calls"]:
        by_key.setdefault(key, set()).add(version)
        # each response carries the version that computed it, even with 48 calls in flight
        np.testing.assert_allclose(y, _expected(mlps[int(version)]), rtol=1e-5, atol=1e-6)
    assert all(len(v) == 1 for v in by_key.values())  # sticky routing keys
    assert set().union(*by_key.values()) == {"1", "2"}
    assert out["afterReset"] == "2"


@needs_node
def test_infer_binary_round_trips_every_datatype(served, tmp_path):
    server, _, _, _ = served
    out = _run(tmp_path, r"""
const c = new ModelClient(cfg.url, { apiKey: cfg.pk, fetch: recordingFetch });
const big = 2n ** 60n + 1n;
const r = await c.infer("echo", {
  f32: tensor(new Float32Array([1.5, -2.25, NaN, Infinity, -Infinity, -0]), [2, 3]),
  f64: tensor(new Float64Array([Math.PI, -1e300]), [2, 1]),
  i8: new Int8Array([-128, 127]), u8: new Uint8Array([0, 255]),
  i16: new Int16Array([-32768, 32767]), u16: new Uint16Array([0, 65535]),
  i32: new Int32Array([-(2 ** 31), 2 ** 31 - 1]), u32: new Uint32Array([0, 2 ** 32 - 1]),
  i64: new BigInt64Array([-big, big]), u64: new BigUint64Array([0n, 2n ** 64n - 1n]),
  b: tensor([true, false, true], [3]),
  scalar: tensor(new Float64Array([7.25]), []),
}, { id: "req-1" });
out.outputs = r.outputs;
out.meta = [r.modelName, r.modelVersion, r.id];
out.nested = { f32: toNested(r.outputs.f32), b: toNested(r.outputs.b), i64: toNested(r.outputs.i64),
  scalar: toNested(r.outputs.scalar) };
out.requests = sent.map((s) => `${s.method} ${new URL(s.url).pathname}`);
out.contentType = sent[0].headers["Content-Type"];
""", _cfg(server))
    o = out["outputs"]
    want = {"f32": ("FP32", [2, 3]), "f64": ("FP64", [2, 1]), "i8": ("INT8", [2]), "u8": ("UINT8", [2]),
            "i16": ("INT16", [2]), "u16": ("UINT16", [2]), "i32": ("INT32", [2]), "u32": ("UINT32", [2]),
            "i64": ("INT64", [2]), "u64": ("UINT64", [2]), "b": ("BOOL", [3]), "scalar": ("FP64", [])}
    assert {k: (v["datatype"], v["shape"]) for k, v in o.items()} == want
    f32 = o["f32"]["data"]
    assert f32.dtype == np.float32 and np.isnan(f32[2]) and np.isinf(f32[3]) and f32[4] == -np.inf
    assert f32[5] == 0 and np.signbit(f32[5]) and list(f32[:2]) == [1.5, -2.25]
    assert o["f64"]["data"].tolist() == [math.pi, -1e300]
    assert o["i8"]["data"].tolist() == [-128, 127] and o["u16"]["data"].tolist() == [0, 65535]
    assert o["i32"]["data"].tolist() == [-2 ** 31, 2 ** 31 - 1] and o["u32"]["data"].tolist() == [0, 2 ** 32 - 1]
    assert o["i64"]["data"].tolist() == [-(2 ** 60 + 1), 2 ** 60 + 1]  # exact beyond 2**53
    assert o["u64"]["data"].tolist() == [0, 2 ** 64 - 1]
    assert o["b"]["data"].tolist() == [1, 0, 1] and o["scalar"]["data"].tolist() == [7.25]
    assert out["meta"] == ["echo", "1", "req-1"]
    n = out["nested"]
    assert n["f32"][0][:2] == [1.5, -2.25] and math.isnan(n["f32"][0][2])
    assert n["b"] == [True, False, True] and n["i64"] == [-(2 ** 60 + 1), 2 ** 60 + 1] and n["scalar"] == 7.25
    # every input had a datatype, so no metadata lookup; one binary request
    assert out["requests"] == ["POST /v2/models/echo/infer"] and out["contentType"] == "application/octet-stream"


HALF_VALUES = [0.0, -0.0, 1.0, -2.5, 0.1, 1 / 3, 1234.5678, 65504.0, 65519.99, 65520.0, 1e6, -1e6, 1e-8,
               2.0 ** -24, 2.0 ** -25, 1.5 * 2.0 ** -25, 3e-8, 6.1e-5, 2.0 ** -14, 2.0 ** -14 - 2.0 ** -24,
               1 + 2.0 ** -11, 1 + 3 * 2.0 ** -11, 1 + 2.0 ** -11 + 2.0 ** -40, -(1 + 2.0 ** -11 + 2.0 ** -40),
               float("inf"), float("-inf"), float("nan")]


def _js_number(v: float) -> str:
    return "NaN" if math.isnan(v) else "Infinity" if v == math.inf else "-Infinity" if v == -math.inf else repr(v)


@needs_node
def test_fp16_is_rounded_once_to_nearest_even_and_decoded_exactly(served, tmp_path):
    server, _, _, _ = served
    out = _run(tmp_path, r"""
const c = new ModelClient(cfg.url, { apiKey: cfg.pk });
const values = cfg.values.map(Number);
const r = await c.infer("half", { x: new Float64Array(values), h: tensor(values, [values.length], "FP16") });
out.decoded = r.outputs.h.data;
out.datatype = r.outputs.h.datatype;
out.sentBits = r.outputs.got.data;
""", _cfg(server, values=[_js_number(v) for v in HALF_VALUES]))
    ref_bits = [_half_bits(v) for v in HALF_VALUES]
    for v, got, ref in zip(HALF_VALUES, out["sentBits"].tolist(), ref_bits):
        if math.isnan(v):
            assert got & 0x7C00 == 0x7C00 and got & 0x3FF, hex(got)
        else:
            assert got == ref, (v, hex(got), hex(ref))  # the client's encoding
    ref = np.array(ref_bits, np.uint16).view(np.float16).astype(np.float32)
    assert out["datatype"] == "FP16" and out["decoded"].dtype == np.float32
    np.testing.assert_array_equal(out["decoded"], ref)  # the client's decoding (NaN == NaN here)
    assert np.array_equal(np.signbit(out["decoded"]), np.signbit(ref))


@needs_node
def test_infer_looks_up_input_names_and_datatypes_once(served, tmp_path):
    server, mlps, emb, _ = served
    out = _run(tmp_path, r"""
const c = new ModelClient(cfg.url, { apiKey: cfg.pk, fetch: recordingFetch });
const a = await c.infer("emb", [[1, 2, 3]]);         // single input, plain array: name and INT64 from the model
const b = await c.infer("emb", [[4, 5, 6]]);         // the signature is cached
const j = await c.infer("clf", cfg.x, { binary: false, version: "1", outputs: ["output"] });  // JSON both ways
out.emb = [a.outputs.output, b.outputs.output];
out.clf = j.outputs.output;
out.requests = sent.map((s) => `${s.method} ${new URL(s.url).pathname}`);
out.datatypes = [header(1).inputs.map((t) => [t.name, t.datatype, t.shape]), header(4).inputs[0].datatype];
out.json = { hasData: Array.isArray(header(4).inputs[0].data), outputs: header(4).outputs,
  type: sent[4].headers["Content-Type"] };
""", _cfg(server))
    assert out["requests"] == ["GET /v1/models/emb", "POST /v2/models/emb/infer", "POST /v2/models/emb/infer",
                               "GET /v1/models/clf/versions/1", "POST /v2/models/clf/versions/1/infer"]
    assert out["datatypes"] == [[["input", "INT64", [1, 3]]], "FP32"]
    w = emb.weight.numpy()
    assert out["emb"][0]["shape"] == [1, 3, 3]
    np.testing.assert_allclose(out["emb"][0]["data"].reshape(1, 3, 3), w[[[1, 2, 3]]], rtol=1e-6)
    np.testing.assert_allclose(out["emb"][1]["data"].reshape(1, 3, 3), w[[[4, 5, 6]]], rtol=1e-6)
    np.testing.assert_allclose(out["clf"]["data"].reshape(2, 3), _expected(mlps[1]), rtol=1e-5, atol=1e-6)
    assert out["json"] == {"hasData": True, "outputs": [{"name": "output"}], "type": "application/json"}


@needs_node
def test_errors_timeouts_and_cancellation(served, tmp_path):
    server, _, _, _ = served
    out = _run(tmp_path, r"""
const anon = new ModelClient(cfg.url);
const c = new ModelClient(cfg.url, { apiKey: cfg.pk });
out.noKey = await failure(anon.predict("clf", cfg.x));
out.noAdmin = await failure(c.setTraffic("clf", { 1: 1 }));
out.unknown = await failure(c.predict("nope", cfg.x));
out.badShape = await failure(c.predict("clf", [[1, 2]]));
out.badVersion = await failure(c.infer("clf", cfg.x, { version: "9" }));
out.inferBadShape = await failure(c.infer("clf", tensor(new Float32Array(3), [1, 3])));  // v2 error body format
out.ragged = await failure(c.infer("echo", { x: [[1, 2], [3]] }));
out.unnamed = await failure(c.infer("pair", [[1, 2]]));
const nan = await c.infer("echo", { x: new Float32Array([NaN, 2]) }, { binary: false });
out.jsonNaN = Array.from(nan.outputs.x.data, Number.isNaN);
out.stillInSync = await c.health();  // the keep-alive connection survived the error responses
out.timeout = await failure(c.predict("slow", [[1]], { timeout: 150 }));
const ctrl = new AbortController();
const pending = c.predict("slow", [[1]], { signal: ctrl.signal });
setTimeout(() => ctrl.abort(), 50);
out.aborted = await failure(pending);
out.metrics = (await c.metrics()).includes("axyvora_requests_total");
""", _cfg(server))
    for key, status, text in [("noKey", 401, "missing credentials"), ("noAdmin", 403, "admin"),
                              ("unknown", 404, "not found"), ("badShape", 400, ""), ("badVersion", 404, "9"),
                              ("inferBadShape", 400, "axis 1 must be 4")]:
        e = out[key]
        assert e["isServerError"] and e["name"] == "ServerError" and e["status"] == status, (key, e)
        assert e["message"].startswith(f"HTTP {status}: ") and text in e["message"] and e["requestId"], (key, e)
    assert out["ragged"]["name"] == "TypeError" and "ragged" in out["ragged"]["message"]
    assert out["unnamed"]["name"] == "TypeError" and "[a, b]" in out["unnamed"]["message"]
    assert out["jsonNaN"] == [True, False]  # null in JSON, in both directions
    assert out["stillInSync"] is True
    assert out["timeout"]["name"] == "TimeoutError" and "150 ms" in out["timeout"]["message"]
    assert out["aborted"]["name"] == "AbortError"
    assert out["metrics"] is True


@needs_node
def test_admin_calls_and_repository_reload(served, tmp_path):
    _, _, _, paths = served
    root = tmp_path / "repo"
    os.makedirs(root / "clf" / "1")
    shutil.copy(paths[1], root / "clf" / "1" / "model.axm")
    with ModelServer(repository=str(root), port=0, auth=APIKeyAuth({AK: ["predict", "admin"]}),
                     access_log=False) as server:
        os.makedirs(root / "clf" / "2")
        shutil.copy(paths[2], root / "clf" / "2" / "model.axm")  # picked up by reload(), not by polling
        out = _run(tmp_path, r"""
const admin = new ModelClient(cfg.url, { apiKey: cfg.ak });
const versions = async () => (await admin.metadata("clf")).versions.map((v) => v.version);
out.before = await versions();
out.report = await admin.reload();
out.after = await versions();
out.setDefault = (await admin.setDefaultVersion("clf", 1)).default_version;
out.answeredBy = (await admin.predict("clf", cfg.x)).modelVersion;
out.unloaded = (await admin.unloadVersion("clf", "2")).versions.map((v) => v.version);
""", _cfg(server))
    assert out["before"] == ["1"] and out["after"] == ["1", "2"] and isinstance(out["report"], dict)
    assert out["setDefault"] == "1" and out["answeredBy"] == "1" and out["unloaded"] == ["1"]


@needs_node
def test_commonjs_module_with_require(served, tmp_path):
    server, mlps, _, _ = served
    out = _run(tmp_path, r"""
const c = new ModelClient(cfg.url, { apiKey: cfg.pk });
out.exports = Object.keys(lib).sort();
out.health = await c.health();
out.y = (await c.infer("clf", tensor(Float32Array.from(cfg.x.flat()), [2, 4]), { version: "2" })).outputs.output;
""", _cfg(server), kind="cjs")
    assert out["exports"] == ["ModelClient", "ServerError", "VERSION", "tensor", "toNested"]
    assert out["health"] is True
    np.testing.assert_allclose(out["y"]["data"].reshape(2, 3), _expected(mlps[2]), rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------- #
# server: CORS and keep-alive connections
# --------------------------------------------------------------------------- #
def _http(server, method, path, headers=None, body=None, conn=None):
    c = conn or http.client.HTTPConnection(*server.address, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, data


def test_cors_preflight_and_response_headers(served):
    server = served[0]
    pre = {"Origin": ORIGIN, "Access-Control-Request-Method": "POST",
           "Access-Control-Request-Headers": "authorization, content-type, inference-header-content-length"}
    status, h, body = _http(server, "OPTIONS", "/v2/models/clf/infer", pre)  # no credentials: preflights have none
    assert status == 204 and body == b""
    assert h["access-control-allow-origin"] == ORIGIN and h["vary"] == "Origin"
    assert "POST" in h["access-control-allow-methods"] and "PUT" in h["access-control-allow-methods"]
    allowed = h["access-control-allow-headers"].lower()
    assert all(x in allowed for x in ("authorization", "content-type", "inference-header-content-length",
                                      "x-routing-key", "x-api-key"))
    assert int(h["access-control-max-age"]) > 0
    status, h, _ = _http(server, "OPTIONS", "/v1/models", {**pre, "Origin": "https://evil.example"})
    assert status == 403 and "access-control-allow-origin" not in h
    auth = {"Authorization": f"Bearer {PK}"}
    status, h, _ = _http(server, "GET", "/v1/models", {**auth, "Origin": ORIGIN})
    assert status == 200 and h["access-control-allow-origin"] == ORIGIN
    assert "x-model-version" in h["access-control-expose-headers"].lower()
    assert "inference-header-content-length" in h["access-control-expose-headers"].lower()
    status, h, _ = _http(server, "GET", "/v1/models", {"Origin": ORIGIN})  # errors are readable by the page too
    assert status == 401 and h["access-control-allow-origin"] == ORIGIN
    status, h, _ = _http(server, "GET", "/v1/models", auth)  # no Origin (not a browser): no CORS headers
    assert status == 200 and "access-control-allow-origin" not in h


def _echo():
    return ServedModel("f", lambda f: {"y": np.asarray(f["input"])})


def test_cors_any_origin_validation_and_default_off():
    with ModelServer({"f": _echo()}, port=0, cors_origins="*", access_log=False) as server:
        status, h, _ = _http(server, "GET", "/healthz", {"Origin": "https://anything.example"})
        assert h["access-control-allow-origin"] == "*" and "vary" not in h
        status, h, _ = _http(server, "OPTIONS", "/v1/models/f:predict", {"Origin": "http://localhost:3000"})
        assert status == 204 and h["access-control-allow-origin"] == "*"
    with ModelServer({"f": _echo()}, port=0, cors_origins=["HTTPS://App.Example/"], access_log=False) as server:
        assert server.cors_origins == frozenset({"https://app.example"})
        assert _http(server, "GET", "/healthz", {"Origin": ORIGIN})[1]["access-control-allow-origin"] == ORIGIN
    for bad in ("app.example.com", "https://app.example.com/path", "https://"):
        with pytest.raises(ValueError, match="CORS origin"):
            ModelServer(None, port=0, cors_origins=bad)  # checked before any model is loaded
    with ModelServer({"f": _echo()}, port=0, access_log=False) as server:  # default: no CORS; OPTIONS is a 501
        status, h, _ = _http(server, "GET", "/healthz", {"Origin": ORIGIN})
        assert status == 200 and "access-control-allow-origin" not in h
        assert _http(server, "OPTIONS", "/healthz", {"Origin": ORIGIN})[0] == 501


def test_keep_alive_connections_survive_responses_that_skip_the_body(served):
    server = served[0]
    body = json.dumps({"inputs": X.tolist()})
    conn = http.client.HTTPConnection(*server.address, timeout=10)
    jsn = {"Content-Type": "application/json"}
    auth = {"Authorization": f"Bearer {PK}", **jsn}
    assert _http(server, "POST", "/v1/models/clf:predict", jsn, body, conn)[0] == 401  # body never read
    assert _http(server, "POST", "/v1/models/nope:predict", auth, body, conn)[0] == 404
    assert _http(server, "POST", "/v1/models/clf:nothing", auth, body, conn)[0] == 404
    status, _, data = _http(server, "POST", "/v1/models/clf:predict", auth, body, conn)  # same socket, in sync
    assert status == 200 and len(json.loads(data)["outputs"]["output"]) == 2
    big = json.dumps({"inputs": np.zeros((400, 784)).tolist()})  # 1.5 MB, refused: the client still gets the 401
    status, h, _ = _http(server, "POST", "/v1/models/clf:predict", jsn, big, conn)
    assert status == 401 and "connection" not in h and len(big) > 1 << 20
    assert _http(server, "POST", "/v1/models/clf:predict", auth, body, conn)[0] == 200
    conn.close()


def test_oversized_and_invalid_bodies_close_the_connection():
    with ModelServer({"f": _echo()}, port=0, max_body_bytes=64, access_log=False) as server:
        status, h, _ = _http(server, "POST", "/v1/models/f:predict", {"Content-Type": "application/json"},
                             json.dumps({"inputs": list(range(100))}))
        assert status == 413 and h["connection"] == "close"
        conn = http.client.HTTPConnection(*server.address, timeout=10)
        conn.putrequest("POST", "/v1/models/f:predict")
        conn.putheader("Content-Length", "-5")
        conn.endheaders()
        r = conn.getresponse()
        assert r.status == 400 and b"Content-Length" in r.read()
        conn.close()


def test_a_client_that_hangs_up_is_logged_not_treated_as_a_failure(caplog):
    gate = threading.Event()

    def model(feed):
        gate.wait(5)
        return {"y": np.asarray(feed["input"])}

    with ModelServer({"m": ServedModel("m", model)}, port=0, access_log=False) as server:
        caplog.set_level(logging.INFO, logger="axyvora.serving")
        sock = socket.create_connection(server.address)
        body = b'{"inputs": [[1.0]]}'
        sock.sendall(b"POST /v1/models/m:predict HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        time.sleep(0.2)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # reset, like a killed tab
        sock.close()
        gate.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any("closed the connection" in r.message for r in caplog.records):
            time.sleep(0.02)
        assert any("closed the connection" in r.message for r in caplog.records)
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert _http(server, "GET", "/healthz")[0] == 200


# --------------------------------------------------------------------------- #
# writing the client
# --------------------------------------------------------------------------- #
def test_javascript_client_source_writer_and_cli(tmp_path, capsys):
    from axyvora import __version__

    esm = javascript_client()
    assert f'export const VERSION = "{__version__}";' in esm and "export class ModelClient" in esm
    assert not re.findall(r"\b(?:require|process|Buffer|__dirname)\b", esm)  # Node-only names: not in browsers
    cjs = javascript_client(tmp_path / "c.cjs", module="cjs")
    assert cjs.startswith('"use strict";') and "\nexport " not in cjs
    assert "module.exports = { VERSION, ServerError, ModelClient, tensor, toNested };" in cjs
    assert (tmp_path / "c.cjs").read_text(encoding="utf-8") == cjs and not (tmp_path / "c.cjs.tmp").exists()
    with pytest.raises(ValueError, match="esm"):
        javascript_client(module="umd")
    assert cli_main(["js-client", str(tmp_path / "a.mjs")]) == 0
    assert (tmp_path / "a.mjs").read_text(encoding="utf-8") == esm
    assert cli_main(["js-client", str(tmp_path / "b.cjs")]) == 0  # CommonJS from the extension
    assert (tmp_path / "b.cjs").read_text(encoding="utf-8") == javascript_client(module="cjs")
    capsys.readouterr()
    assert cli_main(["js-client", "-"]) == 0
    assert capsys.readouterr().out == esm
