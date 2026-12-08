"""JavaScript client for the model server (see :func:`javascript_client`).

One dependency-free file, an ES module or CommonJS, for browsers, Node 18+, Deno and Bun. It mirrors
:class:`~axyvora.serving.ModelClient`:

* the JSON REST API (``/v1``);
* the KServe v2 protocol with Triton's binary tensor extension (``/v2``), so typed arrays travel as raw bytes;
* the admin calls, timeouts, cancellation with ``AbortSignal``, and typed errors.

``tests/test_js_client.py`` runs it in Node against a live :class:`~axyvora.serving.ModelServer`.
"""

from __future__ import annotations

import os
import re
from typing import Union

from .._version import __version__

__all__ = ["javascript_client"]

_EXPORTS = ("VERSION", "ServerError", "ModelClient", "tensor", "toNested")

_SOURCE = r"""// Axyvora ML __AXYVORA_VERSION__: JavaScript client for the model server (`axyvora serve`).
// One dependency-free file for browsers, Node 18+, Deno and Bun. predict() uses the JSON REST API (/v1).
// infer() uses the KServe v2 protocol with Triton's binary tensor extension (/v2): typed arrays go as raw bytes.
// A page on another origin can call the server only if the server allows that origin (--cors-origin).
//
//   import { ModelClient, tensor } from "./axyvora-client.mjs";
//   const client = new ModelClient("http://localhost:8080", { apiKey: "..." });
//   const { outputs } = await client.predict("digits", [[0, 0.5, 1]]);      // nested arrays in and out
//   const res = await client.infer("digits", tensor(pixels, [1, 784]));     // typed arrays in and out
//   res.outputs.output.data;                                                 // a Float32Array

/**
 * @typedef {Float32Array|Float64Array|Int8Array|Int16Array|Int32Array|Uint8Array|Uint16Array|Uint32Array|
 *   BigInt64Array|BigUint64Array} TypedArray
 * @typedef {{data: TypedArray|Array<number|boolean|bigint>, shape: number[], datatype: string}} Tensor
 *   Flat row-major data, its shape and a KServe datatype: BOOL, INT8 to INT64, UINT8 to UINT64, FP16, FP32, FP64.
 * @typedef {{signal?: AbortSignal, timeout?: number, headers?: Object<string, string>}} CallOptions
 *   `timeout` (milliseconds) replaces the client's for this call, `signal` cancels it, `headers` are added to it.
 */

export const VERSION = "__AXYVORA_VERSION__";

const TYPED = {
  BOOL: Uint8Array, UINT8: Uint8Array, INT8: Int8Array, UINT16: Uint16Array, INT16: Int16Array, UINT32: Uint32Array,
  INT32: Int32Array, UINT64: BigUint64Array, INT64: BigInt64Array, FP16: Float32Array, FP32: Float32Array,
  FP64: Float64Array,
};
const WIDTH = {
  BOOL: 1, UINT8: 1, INT8: 1, UINT16: 2, INT16: 2, UINT32: 4, INT32: 4, UINT64: 8, INT64: 8, FP16: 2, FP32: 4,
  FP64: 8,
};
const FROM_NUMPY = {
  bool: "BOOL", uint8: "UINT8", int8: "INT8", uint16: "UINT16", int16: "INT16", uint32: "UINT32", int32: "INT32",
  uint64: "UINT64", int64: "INT64", float16: "FP16", float32: "FP32", float64: "FP64",
};
const LITTLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const F64 = new Float64Array(1);
const W32 = new Uint32Array(F64.buffer);
const HI = LITTLE ? 1 : 0;
const LO = 1 - HI;
const SAFE = BigInt(Number.MAX_SAFE_INTEGER);

/** An HTTP error from the server: `status`, the server's message and the `requestId` to quote in bug reports. */
export class ServerError extends Error {
  constructor(status, message, requestId = null) {
    super(`HTTP ${status}: ${message}`);
    this.name = "ServerError";
    this.status = status;
    this.requestId = requestId;
  }
}

const isView = (v) => ArrayBuffer.isView(v) && !(v instanceof DataView);
const isList = (v) => Array.isArray(v) || isView(v);
const isTensor = (v) => v !== null && typeof v === "object" && !isList(v) && isList(v.data) &&
  Array.isArray(v.shape) && v.shape.every(Number.isInteger);
const isNamed = (v) => v !== null && typeof v === "object" && !isList(v) && !isTensor(v);
const isBig = (v) => v instanceof BigInt64Array || v instanceof BigUint64Array;
const product = (shape) => shape.reduce((a, b) => a * b, 1);
const segment = (s) => encodeURIComponent(String(s));
const modelPath = (model, version) =>
  `/v1/models/${segment(model)}${version == null ? "" : `/versions/${segment(version)}`}`;
const toNumber = (v) => (typeof v === "bigint" ? Number(v) : v);

function datatypeOf(data) {
  if (data instanceof Float32Array) return "FP32";
  if (data instanceof Float64Array) return "FP64";
  if (data instanceof Int32Array) return "INT32";
  if (data instanceof BigInt64Array) return "INT64";
  if (data instanceof Uint8Array || data instanceof Uint8ClampedArray) return "UINT8";
  if (data instanceof Int8Array) return "INT8";
  if (data instanceof Int16Array) return "INT16";
  if (data instanceof Uint16Array) return "UINT16";
  if (data instanceof Uint32Array) return "UINT32";
  if (data instanceof BigUint64Array) return "UINT64";
  if (typeof Float16Array === "function" && data instanceof Float16Array) return "FP16";
  return null;
}

function leafType(data) {
  if (typeof data[0] === "boolean") return "BOOL";
  if (typeof data[0] === "bigint") return "INT64";
  return null;
}

function flatten(value) {
  const shape = [];
  for (let v = value; isList(v); v = v[0]) {
    shape.push(v.length);
    if (v.length === 0) break;
  }
  const data = [];
  const last = shape.length - 1;
  const walk = (v, d) => {
    if (d > last) {
      data.push(v);
      return;
    }
    if (!isList(v) || v.length !== shape[d]) {
      throw new TypeError(`ragged nested array: expected ${shape[d]} items at depth ${d}`);
    }
    for (let i = 0; i < v.length; i++) {
      if (d === last && isList(v[i])) throw new TypeError("ragged nested array: rows have different depths");
      if (d === last) data.push(v[i]);
      else walk(v[i], d + 1);
    }
  };
  walk(value, 0);
  return { data, shape };
}

function asTensor(value, name, hint = null) {
  let data;
  let shape;
  let datatype = null;
  if (isTensor(value)) {
    ({ data, shape } = value);
    datatype = value.datatype || null;
  } else if (isView(value)) {
    data = value;
    shape = [value.length];
  } else if (Array.isArray(value)) {
    ({ data, shape } = flatten(value));
  } else if (["number", "boolean", "bigint"].includes(typeof value)) {
    data = [value];
    shape = [];
  } else {
    throw new TypeError(`input ${name}: expected an array, a typed array or a tensor {data, shape}`);
  }
  datatype = String(datatype || datatypeOf(data) || hint || leafType(data) || "FP32").toUpperCase();
  if (!TYPED[datatype]) throw new TypeError(`input ${name}: unsupported datatype ${datatype}`);
  if (!shape.every((d) => Number.isInteger(d) && d >= 0)) {
    throw new TypeError(`input ${name}: invalid shape [${shape}]`);
  }
  if (product(shape) !== data.length) {
    throw new TypeError(`input ${name}: ${data.length} values do not fit shape [${shape}]`);
  }
  return { data, shape: [...shape], datatype };
}

function toHalf(value) {
  // a double to IEEE 754 half-precision bits, rounding to nearest even (one rounding, straight from 64 bits)
  F64[0] = value;
  const hi = W32[HI];
  const lo = W32[LO];
  const sign = (hi >>> 16) & 0x8000;
  const exp = (hi >>> 20) & 0x7ff;
  if (exp === 0x7ff) return sign | 0x7c00 | ((hi & 0xfffff) || lo ? 0x200 : 0);
  const e = exp - 1008;
  if (e >= 31) return sign | 0x7c00;
  if (e < -10) return sign;
  const m = e > 0 ? hi & 0xfffff : (hi & 0xfffff) | 0x100000;
  const shift = e > 0 ? 10 : 11 - e;
  const rest = m & ((1 << shift) - 1);
  const half = 1 << (shift - 1);
  let h = m >>> shift;
  if (rest > half || (rest === half && (lo !== 0 || (h & 1)))) h += 1;
  return sign | (e > 0 ? (e << 10) + h : h);
}

function fromHalf(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return sign * m * 2 ** -24;
  if (e === 31) return m ? NaN : sign * Infinity;
  return sign * (1024 + m) * 2 ** (e - 25);
}

function typed(data, datatype) {
  const T = TYPED[datatype];
  if (datatype === "BOOL") return Uint8Array.from(data, (v) => (v ? 1 : 0));
  if (datatype === "FP16") return Uint16Array.from(data, (v) => toHalf(Number(v)));
  if (data instanceof T) return data;
  if (T === BigInt64Array || T === BigUint64Array) return T.from(data, (v) => BigInt(v));
  if (isView(data) && !isBig(data)) return new T(data);
  return T.from(data, Number);
}

function swapped(bytes, width) {
  const out = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i += width) {
    for (let j = 0; j < width; j++) out[i + j] = bytes[i + width - 1 - j];
  }
  return out;
}

function toBytes(arr) {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  return LITTLE || arr.BYTES_PER_ELEMENT === 1 ? bytes : swapped(bytes, arr.BYTES_PER_ELEMENT);
}

function fromBytes(bytes, datatype, shape, name) {
  const width = WIDTH[datatype];
  if (!width) throw new Error(`output ${name}: unsupported datatype ${datatype}`);
  const n = product(shape);
  if (bytes.byteLength !== n * width) {
    throw new Error(`output ${name}: ${bytes.byteLength} bytes do not fit shape [${shape}] of ${datatype}`);
  }
  const own = LITTLE || width === 1 ? bytes.slice() : swapped(bytes, width);
  if (datatype === "FP16") {
    const halves = new Uint16Array(own.buffer, 0, n);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = fromHalf(halves[i]);
    return out;
  }
  return new TYPED[datatype](own.buffer, 0, n);
}

function fromJson(data, datatype, shape, name) {
  const T = TYPED[datatype];
  if (!T) throw new Error(`output ${name}: unsupported datatype ${datatype}`);
  const flat = Array.isArray(data) ? data.flat(Infinity) : [data];
  if (flat.length !== product(shape)) throw new Error(`output ${name}: ${flat.length} values do not fit [${shape}]`);
  if (T === BigInt64Array || T === BigUint64Array) return T.from(flat, (v) => BigInt(v));
  return T.from(flat, (v) => (v === null ? NaN : Number(v)));
}

function jsonData(t) {
  return t.datatype === "BOOL" ? Array.from(t.data, Boolean) : Array.from(t.data, Number);
}

function nest(data, shape, convert) {
  if (shape.length === 0) return convert(data[0]);
  const steps = shape.map((_, d) => product(shape.slice(d + 1)));
  const last = shape.length - 1;
  const build = (d, off) => {
    const out = new Array(shape[d]);
    for (let i = 0; i < shape[d]; i++) {
      out[i] = d === last ? convert(data[off + i]) : build(d + 1, off + i * steps[d]);
    }
    return out;
  };
  return build(0, 0);
}

function plain(v) {
  if (isTensor(v)) return nest(v.data, v.shape, v.datatype === "BOOL" ? Boolean : toNumber);
  if (isView(v)) return Array.from(v, toNumber);
  if (Array.isArray(v)) return v.map(plain);
  return toNumber(v);
}

function concat(parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function withHeaders(headers, routingKey, requestId) {
  const out = { ...(headers || {}) };
  if (routingKey != null) out["X-Routing-Key"] = String(routingKey);
  if (requestId != null) out["X-Request-ID"] = String(requestId);
  return out;
}

function timeoutError(method, path, ms) {
  const message = `${method} ${path} timed out after ${ms} ms`;
  if (typeof DOMException === "function") return new DOMException(message, "TimeoutError");
  const e = new Error(message);
  e.name = "TimeoutError";
  return e;
}

async function serverError(res, requestId) {
  let message = res.statusText || "request failed";
  let rid = requestId;
  try {
    const err = JSON.parse(await res.text()).error;
    if (typeof err === "string") message = err;
    else if (err && err.message) {
      message = err.message;
      rid = rid || err.request_id || null;
    }
  } catch {
    // not a JSON error body (a proxy's error page, ...): keep the status text
  }
  return new ServerError(res.status, message, rid);
}

async function readInfer(res) {
  const length = res.headers.get("Inference-Header-Content-Length");
  let head;
  let blob = new Uint8Array(0);
  if (length !== null) {
    const buf = new Uint8Array(await res.arrayBuffer());
    const n = Number(length);
    if (!Number.isInteger(n) || n < 0 || n > buf.length) {
      throw new Error(`invalid Inference-Header-Content-Length: ${length}`);
    }
    head = JSON.parse(new TextDecoder().decode(buf.subarray(0, n)));
    blob = buf.subarray(n);
  } else if ((res.headers.get("Content-Type") || "").startsWith("application/octet-stream")) {
    throw new Error("binary response without a readable Inference-Header-Content-Length header (a server on " +
      "another origin must expose it: start it with --cors-origin)");
  } else {
    const text = await res.text();
    try {
      head = JSON.parse(text);
    } catch (e) {
      throw new Error(`cannot parse the server's JSON response (${e.message}); JSON tensors cannot carry NaN ` +
        "or Infinity: use binary outputs");
    }
  }
  const outputs = {};
  let off = 0;
  for (const o of head.outputs || []) {
    const size = o.parameters && o.parameters.binary_data_size;
    let data;
    if (size != null) {
      data = fromBytes(blob.subarray(off, off + size), o.datatype, o.shape, o.name);
      off += size;
    } else {
      data = fromJson(o.data, o.datatype, o.shape, o.name);
    }
    outputs[o.name] = { data, shape: o.shape, datatype: o.datatype };
  }
  return { outputs, modelName: head.model_name ?? null, modelVersion: head.model_version ?? null,
    id: head.id ?? null };
}

/**
 * A tensor for infer(): `tensor(new Float32Array(784), [1, 784])`. `data` is flat and row-major, or nested arrays
 * (then `shape` may be left out). `datatype` defaults to the typed array's type; for plain arrays it is BOOL for
 * booleans, INT64 for BigInts and FP32 for numbers.
 * @returns {Tensor}
 */
export function tensor(data, shape = null, datatype = null) {
  if (shape == null) {
    if (isView(data)) shape = [data.length];
    else ({ data, shape } = flatten(data));
  }
  return asTensor({ data, shape, datatype }, "tensor");
}

/** Nested arrays from a tensor: BOOL as booleans, 64-bit integers as numbers when they are safe integers. */
export function toNested(t) {
  const big = (v) => (v <= SAFE && v >= -SAFE ? Number(v) : v);
  const convert = t.datatype === "BOOL" ? Boolean : typeof t.data[0] === "bigint" ? big : (v) => v;
  return nest(t.data, t.shape, convert);
}

/** Client for an Axyvora model server: `new ModelClient("http://localhost:8080", {apiKey})`. */
export class ModelClient {
  /**
   * @param {string} baseUrl  the server, e.g. "http://localhost:8080" (a path prefix behind a proxy is kept)
   * @param {{apiKey?: string, timeout?: number, headers?: Object<string, string>, fetch?: Function}} [options]
   *   `apiKey` is sent as `Authorization: Bearer <key>`. `timeout` is in milliseconds (default 30000; 0 means
   *   none). `headers` go with every request. `fetch` replaces the global fetch (tests, proxies, old runtimes).
   */
  constructor(baseUrl, { apiKey = null, timeout = 30000, headers = {}, fetch = null } = {}) {
    if (typeof baseUrl !== "string") throw new TypeError("baseUrl must be a string such as http://localhost:8080");
    const impl = fetch || (typeof globalThis.fetch === "function" ? globalThis.fetch.bind(globalThis) : null);
    if (!impl) throw new Error("this runtime has no fetch(): use Node 18+, a browser, Deno or Bun, or pass {fetch}");
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.apiKey = apiKey;
    this.timeout = timeout;
    this.headers = { ...headers };
    /** The version that answered the most recently completed predict() or infer() call. */
    this.lastModelVersion = null;
    this._fetch = impl;
    this._signatures = new Map();
  }

  /** `true` when the server is live (`GET /healthz`). @param {CallOptions} [options] */
  async health(options = {}) {
    return (await this.request("GET", "/healthz", options)).status === "ok";
  }

  /** `true` when every model is loaded (`GET /readyz`), `false` while it starts or shuts down. */
  async ready(options = {}) {
    return (await this._send("GET", "/readyz", { ...options, accept: [503] })).status === 200;
  }

  /** The served models with their signatures, versions and traffic split (`GET /v1/models`). */
  async models(options = {}) {
    return (await this.request("GET", "/v1/models", options)).models;
  }

  /** A model's signature, versions and traffic, or one version's details (`{version}`). */
  async metadata(model, { version = null, ...options } = {}) {
    return this.request("GET", modelPath(model, version), options);
  }

  /**
   * Run a model with the JSON API (`POST /v1/models/<model>:predict`).
   *
   * `inputs` is nested arrays (or a typed array or tensor) for a single-input model, or `{name: value}`. Resolves
   * to `{outputs, modelVersion, latencyMs, requestId}`, with nested arrays as outputs. JSON has no NaN or
   * Infinity, so non-finite outputs arrive as null: use infer() when they matter.
   * @param {{version?: string, routingKey?: string, requestId?: string} & CallOptions} [options]
   *   `version` pins a version; `routingKey` keeps a caller on one side of a traffic split.
   */
  async predict(model, inputs, { version = null, routingKey = null, requestId = null, ...options } = {}) {
    const payload = isNamed(inputs)
      ? Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, plain(v)]))
      : plain(inputs);
    const r = await this._send("POST", `${modelPath(model, version)}:predict`, {
      ...options, body: JSON.stringify({ inputs: payload }), type: "application/json",
      headers: withHeaders(options.headers, routingKey, requestId),
    });
    this.lastModelVersion = r.body.model_version ?? null;
    return { outputs: r.body.outputs, modelVersion: r.body.model_version ?? null,
      latencyMs: r.body.latency_ms ?? null, requestId: r.requestId };
  }

  /**
   * Run a model with the KServe v2 protocol (`POST /v2/models/<model>/infer`).
   *
   * By default (`binary: true`) tensors travel as raw little-endian bytes; with `binary: false` they go as JSON.
   * `inputs` is a tensor, typed array or nested arrays for a single-input model, or `{name: value}`. Plain arrays
   * take the datatype the model declares; the client looks it up once per model and caches it.
   *
   * Resolves to `{outputs, modelName, modelVersion, id, requestId}`. Each output is a Tensor:
   * FP16 is decoded to a Float32Array, INT64 and UINT64 are BigInt64Array and BigUint64Array, and BOOL is a
   * Uint8Array of 0 and 1.
   * @param {{version?: string, routingKey?: string, requestId?: string, outputs?: string[], binary?: boolean,
   *   id?: string} & CallOptions} [options]  `outputs` selects outputs by name; `id` is echoed back.
   */
  async infer(model, inputs, { version = null, routingKey = null, requestId = null, outputs = null, binary = true,
    id = null, ...options } = {}) {
    const named = isNamed(inputs);
    const typedIn = (v) => isView(v) || (isTensor(v) && (Boolean(v.datatype) || isView(v.data)));
    const sig = named && Object.values(inputs).every(typedIn)
      ? null : await this._signature(model, version, options.timeout);
    let entries;
    if (named) {
      entries = Object.entries(inputs);
    } else {
      const names = (sig.inputs || []).map((s) => s.name);
      if (names.length !== 1) {
        throw new TypeError(`model ${model} has inputs [${names.join(", ")}]: pass {name: value} for each`);
      }
      entries = [[names[0], inputs]];
    }
    const declared = new Map((sig ? sig.inputs || [] : []).map((s) => [s.name, FROM_NUMPY[s.dtype] || null]));
    const tensors = entries.map(([name, v]) => [name, asTensor(v, name, declared.get(name))]);
    const head = { inputs: [] };
    if (id != null) head.id = String(id);
    const headers = withHeaders(options.headers, routingKey, requestId);
    let body;
    let type;
    if (binary) {
      const parts = [];
      for (const [name, t] of tensors) {
        const bytes = toBytes(typed(t.data, t.datatype));
        head.inputs.push({ name, shape: t.shape, datatype: t.datatype,
          parameters: { binary_data_size: bytes.byteLength } });
        parts.push(bytes);
      }
      head.parameters = { binary_data_output: true };
      if (outputs) head.outputs = outputs.map((name) => ({ name, parameters: { binary_data: true } }));
      const json = new TextEncoder().encode(JSON.stringify(head));
      body = concat([json, ...parts]);
      type = "application/octet-stream";
      headers["Inference-Header-Content-Length"] = String(json.byteLength);
    } else {
      head.inputs = tensors.map(([name, t]) => ({ name, shape: t.shape, datatype: t.datatype, data: jsonData(t) }));
      if (outputs) head.outputs = outputs.map((name) => ({ name }));
      body = JSON.stringify(head);
      type = "application/json";
    }
    const path = `/v2/models/${segment(model)}${version == null ? "" : `/versions/${segment(version)}`}/infer`;
    const r = await this._send("POST", path, { ...options, body, type, headers, as: "infer" });
    this.lastModelVersion = r.modelVersion;
    return { outputs: r.outputs, modelName: r.modelName, modelVersion: r.modelVersion, id: r.id,
      requestId: r.requestId };
  }

  /** Admin: split traffic between versions, e.g. `{"1": 0.9, "2": 0.1}`; `{}` returns to the default version. */
  async setTraffic(model, weights, options = {}) {
    return this.request("PUT", `/v1/models/${segment(model)}/traffic`, { ...options, body: weights });
  }

  /** Admin: make `version` the default. */
  async setDefaultVersion(model, version, options = {}) {
    return this.request("PUT", `/v1/models/${segment(model)}/default`,
      { ...options, body: { version: String(version) } });
  }

  /** Admin: unload a version; the server lets its in-flight requests finish first. */
  async unloadVersion(model, version, options = {}) {
    return this.request("DELETE", modelPath(model, version), options);
  }

  /** Admin: re-scan the server's model repository now; resolves to its report. */
  async reload(options = {}) {
    return this.request("POST", "/v1/repository:reload", { ...options, body: {} });
  }

  /** Prometheus metrics, as text (`GET /metrics`). */
  async metrics(options = {}) {
    return this.request("GET", "/metrics", options);
  }

  /**
   * Low-level: send any request. A `body` is sent as JSON. Resolves to the parsed JSON response (or its text).
   * @param {{body?: any} & CallOptions} [options]
   */
  async request(method, path, { body, ...options } = {}) {
    const json = body !== undefined;
    const r = await this._send(method, path, {
      ...options, body: json ? JSON.stringify(body) : null, type: json ? "application/json" : null,
    });
    return r.body;
  }

  _signature(model, version, timeout) {
    const key = `${model}\n${version ?? ""}`;
    let found = this._signatures.get(key);
    if (!found) {
      found = this.metadata(model, { version, timeout }).catch((e) => {
        this._signatures.delete(key);
        throw e;
      });
      this._signatures.set(key, found);
    }
    return found;
  }

  async _send(method, path, { body = null, type = null, headers = null, signal = null, timeout = null,
    accept = null, as = "body" } = {}) {
    const all = { ...this.headers, ...(headers || {}) };
    if (this.apiKey) all.Authorization = `Bearer ${this.apiKey}`;
    if (type) all["Content-Type"] = type;
    const ms = timeout ?? this.timeout;
    const ctrl = new AbortController();
    const cancel = () => ctrl.abort(signal.reason);
    if (signal) {
      if (signal.aborted) cancel();
      else signal.addEventListener("abort", cancel, { once: true });
    }
    let expired = null;
    const timer = ms > 0 ? setTimeout(() => ctrl.abort((expired = timeoutError(method, path, ms))), ms) : null;
    try {
      const res = await this._fetch(this.baseUrl + path, { method, headers: all, body, signal: ctrl.signal });
      const requestId = res.headers.get("X-Request-ID") || null;
      if (!res.ok && !(accept && accept.includes(res.status))) throw await serverError(res, requestId);
      if (as === "infer") return { ...(await readInfer(res)), requestId };
      const text = await res.text();
      const isJson = (res.headers.get("Content-Type") || "").startsWith("application/json");
      return { status: res.status, requestId, body: isJson && text ? JSON.parse(text) : text };
    } catch (e) {
      throw expired || e;
    } finally {
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", cancel);
    }
  }
}
"""


def javascript_client(path: Union[str, os.PathLike, None] = None, *, module: str = "esm") -> str:
    """Source of the JavaScript client for :class:`~axyvora.serving.ModelServer`; also written to ``path``.

    One dependency-free file for browsers, Node 18+, Deno and Bun: ``module="esm"`` (default) for ``import``
    and ``<script type="module">``, ``"cjs"`` for ``require()``. A page on another origin can call the server
    only if the server allows that origin (``ModelServer(cors_origins=...)``, ``axyvora serve --cors-origin``).
    The CLI writes it too: ``axyvora js-client axyvora-client.mjs``. ::

        import { ModelClient, tensor } from "./axyvora-client.mjs";
        const client = new ModelClient("http://localhost:8080", { apiKey });
        const { outputs } = await client.predict("digits", rows);             // JSON, nested arrays
        const res = await client.infer("digits", tensor(pixels, [1, 784]));    // binary, typed arrays
    """
    if module not in ("esm", "cjs"):
        raise ValueError(f"module must be 'esm' or 'cjs', got {module!r}")
    src = _SOURCE.replace("__AXYVORA_VERSION__", __version__)
    if module == "cjs":
        src = ('"use strict";\n' + re.sub(r"^export ", "", src, flags=re.M)
               + f"\nmodule.exports = {{ {', '.join(_EXPORTS)} }};\n")
    if path is not None:
        target = os.fspath(path)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
        os.replace(tmp, target)
    return src
