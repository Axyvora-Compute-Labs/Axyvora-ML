"""Generate a dependency-free JavaScript module that runs a model in browsers, Node, Deno and Bun.

The exported graph is first simplified by the graph compiler (common subexpressions, BatchNorm folded
into the preceding convolution or dense layer, LayerNorm / RMSNorm patterns fused). It is then
lowered to a list of ops for a small JavaScript interpreter that ships inside the module, with the
weights (base64, little-endian float32, or int8 with one float32 scale per output row):

* dense layers and matrix products, 2-D convolutions (1-D ones export as 2-D) with any stride,
  padding, dilation and groups, transposed convolutions, max / average pooling;
* LayerNorm, RMSNorm (and GroupNorm / InstanceNorm, which export as LayerNorm plus reshapes),
  BatchNorm (folded, or as per-channel arithmetic), attention (with causal or constant masks and
  grouped key/value heads), embedding lookups, and recurrent cells, which the exporter unrolls;
* elementwise math with NumPy broadcasting, comparisons and ``where``, reductions, softmax,
  cumulative sums, and the data movement between them (reshape, transpose, slicing,
  concatenation, padding, repeat / upsampling, pixel shuffle).

The program is a DAG over value slots, so residual connections and other branches work. Buffers are
dropped after their last use, and elementwise ops run in place when their input is dead. The batch
can have any size at run time: every sample is computed independently. Ops that would mix the
samples of a batch (a reduction or softmax over the batch axis, a reshape that merges it with
another axis) are refused with :class:`~axyvora._chain.ChainError` instead of being compiled
wrongly, like any op the interpreter does not have.

Each data-movement op is compiled from what it does rather than from its attributes: it is run on
an input that holds every element's own index, and the result is stored as a strided view, a
scatter or an explicit index map. Sums run in double precision.
"""

from __future__ import annotations

import base64
import json
import os
from collections import Counter
from typing import Any, Optional

import numpy as np

from . import _chain
from ._chain import ChainError
from ._version import __version__

_PROBE_BATCH = 3  # batch size the graph is evaluated with when the batch is dynamic (>= 2, to find the batch axis)

_UNARY = {
    "Neg": "neg", "Exp": "exp", "Log": "log", "Log1p": "log1p", "Expm1": "expm1", "Sqrt": "sqrt", "Sin": "sin",
    "Cos": "cos", "Tan": "tan", "Arctan": "atan", "Tanh": "tanh", "Sigmoid": "sigmoid", "LogSigmoid": "logsig",
    "Relu": "relu", "Silu": "silu", "Abs": "abs", "Sign": "sign", "Floor": "floor", "Ceil": "ceil", "Erf": "erf",
    "Reciprocal": "recip", "LogicalNot": "not", "IsNan": "isnan", "IsInf": "isinf", "IsFinite": "isfinite",
}
_BINARY = {
    "Add": "add", "Sub": "sub", "Mul": "mul", "Div": "div", "Pow": "pow", "Maximum": "max", "Minimum": "min",
    "FloorDivide": "fdiv", "Remainder": "mod", "Equal": "eq", "NotEqual": "ne", "Greater": "gt",
    "GreaterEqual": "ge", "Less": "lt", "LessEqual": "le", "LogicalAnd": "and", "LogicalOr": "or",
    "LogicalXor": "xor",
}
_REDUCE = {
    "Sum": "sum", "Mean": "mean", "Max": "max", "Min": "min", "Prod": "prod", "Var": "var", "LogSumExp": "lse",
    "ArgMax": "argmax", "ArgMin": "argmin", "Any": "any", "All": "all",
}
_VIEWS = {"Reshape", "Flatten", "Unflatten", "ExpandDims", "Squeeze", "Identity", "StopGradient", "Copy"}
_MOVES = {"Transpose", "Flip", "BroadcastTo", "Repeat", "Tile", "Pad", "Tril", "Triu"}
_OTHER = {
    "Linear", "MatMul", "Conv2d", "ConvTranspose2d", "MaxPool2d", "AvgPool2d", "FusedLayerNorm", "FusedRMSNorm",
    "Attention", "Softmax", "LogSoftmax", "Cumsum", "Concatenate", "GetItem", "Where", "Cast", "CastNoGrad",
    "LeakyRelu", "Elu", "Gelu", "Softplus", "Clip", "PowScalar", "Round", "NanToNum",
}
SUPPORTED_OPS = frozenset(set(_UNARY) | set(_BINARY) | set(_REDUCE) | _VIEWS | _MOVES | _OTHER)

_RUNTIME = r"""
function bytes(b64) {
  if (typeof atob === "function") {
    const s = atob(b64), out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  return new Uint8Array(Buffer.from(b64, "base64"));
}
const RAW = bytes(DATA);
const VIEW = new DataView(RAW.buffer, RAW.byteOffset, RAW.byteLength);
function f32(off, n) {  // little-endian on every platform
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = VIEW.getFloat32(off + 4 * i, true);
  return a;
}
function i32(off, n) {
  const a = new Int32Array(n);
  for (let i = 0; i < n; i++) a[i] = VIEW.getInt32(off + 4 * i, true);
  return a;
}
function i8(off, n) { return new Int8Array(RAW.buffer.slice(RAW.byteOffset + off, RAW.byteOffset + off + n)); }
const WEIGHTS = WTS.map((w) => ({
  W: w.q ? i8(w.w, w.wn) : f32(w.w, w.wn), S: w.q ? f32(w.s, w.sn) : null, B: w.b === null ? null : f32(w.b, w.bn),
}));
const K0 = new Array(SLOTS).fill(null);
for (const [s, off, n] of CONSTS) K0[s] = f32(off, n);

// Flat offsets of every element of `shape` (row-major) in a buffer with element strides `st`.
function positions(shape, st, off) {
  let n = 1;
  for (const d of shape) n *= d;
  const out = new Int32Array(n), r = shape.length, idx = new Array(r).fill(0);
  let pos = off;
  for (let i = 0; i < n; i++) {
    out[i] = pos;
    for (let d = r - 1; d >= 0; d--) {
      idx[d]++; pos += st[d];
      if (idx[d] < shape[d]) break;
      pos -= st[d] * shape[d]; idx[d] = 0;
    }
  }
  return out;
}

function fin(acc, c, s, b) { return (s ? acc * s[c] : acc) + (b ? b[c] : 0); }

// The weights of each group of a grouped convolution, as views (no copies).
function groups(P, G, Og, K) {
  if (G === 1) return [P];
  const out = [];
  for (let g = 0; g < G; g++) {
    const a = g * Og, b = a + Og;
    out.push({W: P.W.subarray(a * K, b * K), S: P.S && P.S.subarray(a, b), B: P.B && P.B.subarray(a, b)});
  }
  return out;
}

// y[yo + r*ry + o*ro] = sum_i x[xo + r*nin + i] * W[o*nin + i] (times the row scale, plus the bias)
// for r < rows, o < nout. Register-blocked: four weight rows against two input rows, so every load
// feeds several multiply-adds. Sums are in double.
function gemm(x, xo, rows, nin, P, nout, y, yo, ry, ro) {
  const w = P.W, s = P.S, b = P.B;
  let r = 0;
  for (; r + 1 < rows; r += 2) {
    const xa = xo + r * nin, xb = xa + nin, ya = yo + r * ry, yb = ya + ry;
    let o = 0;
    for (; o + 3 < nout; o += 4) {
      const c = o, w0 = c * nin, w1 = w0 + nin, w2 = w1 + nin, w3 = w2 + nin;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      for (let i = 0; i < nin; i++) {
        const u = x[xa + i], v = x[xb + i];
        const p0 = w[w0 + i], p1 = w[w1 + i], p2 = w[w2 + i], p3 = w[w3 + i];
        a0 += p0 * u; a1 += p1 * u; a2 += p2 * u; a3 += p3 * u;
        c0 += p0 * v; c1 += p1 * v; c2 += p2 * v; c3 += p3 * v;
      }
      const ka = ya + o * ro, kb = yb + o * ro;
      y[ka] = fin(a0, c, s, b); y[ka + ro] = fin(a1, c + 1, s, b);
      y[ka + 2 * ro] = fin(a2, c + 2, s, b); y[ka + 3 * ro] = fin(a3, c + 3, s, b);
      y[kb] = fin(c0, c, s, b); y[kb + ro] = fin(c1, c + 1, s, b);
      y[kb + 2 * ro] = fin(c2, c + 2, s, b); y[kb + 3 * ro] = fin(c3, c + 3, s, b);
    }
    for (; o < nout; o++) {
      const c = o, wo = c * nin;
      let a = 0, d = 0;
      for (let i = 0; i < nin; i++) { const p = w[wo + i]; a += p * x[xa + i]; d += p * x[xb + i]; }
      y[ya + o * ro] = fin(a, c, s, b); y[yb + o * ro] = fin(d, c, s, b);
    }
  }
  if (r < rows) {  // one row left
    const xa = xo + r * nin, ya = yo + r * ry;
    let o = 0;
    for (; o + 3 < nout; o += 4) {
      const c = o, w0 = c * nin, w1 = w0 + nin, w2 = w1 + nin, w3 = w2 + nin;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (let i = 0; i < nin; i++) {
        const u = x[xa + i];
        a0 += w[w0 + i] * u; a1 += w[w1 + i] * u; a2 += w[w2 + i] * u; a3 += w[w3 + i] * u;
      }
      const ka = ya + o * ro;
      y[ka] = fin(a0, c, s, b); y[ka + ro] = fin(a1, c + 1, s, b);
      y[ka + 2 * ro] = fin(a2, c + 2, s, b); y[ka + 3 * ro] = fin(a3, c + 3, s, b);
    }
    for (; o < nout; o++) {
      const c = o, wo = c * nin;
      let a = 0;
      for (let i = 0; i < nin; i++) a += w[wo + i] * x[xa + i];
      y[ya + o * ro] = fin(a, c, s, b);
    }
  }
}

function erf(x) {
  const z = Math.abs(x);
  if (z < 0.5) {  // Taylor series, accurate to double precision here
    const z2 = x * x;
    let term = x, sum = x;
    for (let k = 1; k < 12; k++) { term *= -z2 / k; sum += term / (2 * k + 1); }
    return 1.1283791670955126 * sum;
  }
  const t = 1 / (1 + 0.5 * z);  // Numerical Recipes erfc: fractional error below 1.2e-7
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - r : r - 1;
}

function rint(v) {  // round half to even, like NumPy
  const f = Math.floor(v), d = v - f;
  return d < 0.5 ? f : d > 0.5 ? f + 1 : (f % 2 === 0 ? f : f + 1);
}

function binary(f, y, yo, a, ao, as, b, bo, bs, n) {  // y[yo + i] = a[ao + i*as] (op) b[bo + i*bs]
  switch (f) {
    case "add": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] + b[bo + i * bs]; break;
    case "sub": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] - b[bo + i * bs]; break;
    case "mul": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] * b[bo + i * bs]; break;
    case "div": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] / b[bo + i * bs]; break;
    case "pow": for (let i = 0; i < n; i++) y[yo + i] = Math.pow(a[ao + i * as], b[bo + i * bs]); break;
    case "max": for (let i = 0; i < n; i++) y[yo + i] = Math.max(a[ao + i * as], b[bo + i * bs]); break;
    case "min": for (let i = 0; i < n; i++) y[yo + i] = Math.min(a[ao + i * as], b[bo + i * bs]); break;
    case "fdiv": for (let i = 0; i < n; i++) y[yo + i] = Math.floor(a[ao + i * as] / b[bo + i * bs]); break;
    case "mod":
      for (let i = 0; i < n; i++) {
        const v = b[bo + i * bs];
        let r = a[ao + i * as] % v;
        if (r !== 0 && (r < 0) !== (v < 0)) r += v;
        y[yo + i] = r;
      }
      break;
    case "eq": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] === b[bo + i * bs] ? 1 : 0; break;
    case "ne": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] !== b[bo + i * bs] ? 1 : 0; break;
    case "gt": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] > b[bo + i * bs] ? 1 : 0; break;
    case "ge": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] >= b[bo + i * bs] ? 1 : 0; break;
    case "lt": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] < b[bo + i * bs] ? 1 : 0; break;
    case "le": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] <= b[bo + i * bs] ? 1 : 0; break;
    case "and": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] !== 0 && b[bo + i * bs] !== 0 ? 1 : 0; break;
    case "or": for (let i = 0; i < n; i++) y[yo + i] = a[ao + i * as] !== 0 || b[bo + i * bs] !== 0 ? 1 : 0; break;
    case "xor":
      for (let i = 0; i < n; i++) y[yo + i] = (a[ao + i * as] !== 0) !== (b[bo + i * bs] !== 0) ? 1 : 0;
      break;
    default: throw new Error("unknown op " + f);
  }
}

// An operand of a broadcasting op for sample k, laid out like the output: [array, offset].
// Broadcast constants are expanded once; broadcast runtime values are gathered into a scratch buffer.
function flat(D, V, k, n, sh) {
  const X = V[D.s];
  if (D.p === "f") return [X, k * D.ns];
  if (!D.map) D.map = positions(sh, D.st, 0);
  const m = D.map;
  if (D.ns === 0) {
    if (!D.full) { D.full = new Float32Array(n); for (let i = 0; i < n; i++) D.full[i] = X[m[i]]; }
    return [D.full, 0];
  }
  const t = D.tmp || (D.tmp = new Float32Array(n)), base = k * D.ns;
  for (let i = 0; i < n; i++) t[i] = X[base + m[i]];
  return [t, 0];
}

function pool(L, V, batch, isMax) {
  const x = V[L.a], planes = batch * L.C, H = L.H, Wd = L.Wd, KH = L.KH, KW = L.KW, SH = L.SH, SW = L.SW;
  const PT = L.PT, PL = L.PL, HO = L.HO, WO = L.WO, inv = 1 / (KH * KW), y = new Float32Array(planes * HO * WO);
  for (let p = 0, q = 0; p < planes; p++) {
    const xp = p * H * Wd;
    for (let oy = 0; oy < HO; oy++) {
      for (let ox = 0; ox < WO; ox++, q++) {
        let m = isMax ? -Infinity : 0;
        for (let i = 0; i < KH; i++) {
          const iy = oy * SH - PT + i;
          if (iy < 0 || iy >= H) continue;
          const xr = xp + iy * Wd;
          for (let j = 0; j < KW; j++) {
            const ix = ox * SW - PL + j;
            if (ix < 0 || ix >= Wd) continue;
            const v = x[xr + ix];
            if (!isMax) m += v;
            else if (v > m || v !== v) m = v;
          }
        }
        y[q] = isMax ? m : m * inv;
      }
    }
  }
  V[L.o] = y;
}

const NEG = -3.4028234663852886e38;  // what masked attention scores are set to (float32 minimum)

const RUN = {
  gemm(L, V, batch) {
    const y = new Float32Array(batch * L.n);
    gemm(V[L.a], 0, batch * L.rows, L.I, WEIGHTS[L.wt], L.O, y, 0, L.O, 1);
    V[L.o] = y;
  },
  conv(L, V, batch) {  // im2col per sample and group, then the blocked gemm
    const x = V[L.a], C = L.C, H = L.H, Wd = L.Wd, G = L.G, Cg = C / G, Og = L.O / G;
    const KH = L.KH, KW = L.KW, SH = L.SH, SW = L.SW, PT = L.PT, PL = L.PL, DH = L.DH, DW = L.DW;
    const HO = L.HO, WO = L.WO, HW = H * Wd, PO = HO * WO, K = Cg * KH * KW, nin = C * HW, n = L.n;
    const y = new Float32Array(batch * n), cols = new Float32Array(PO * K);
    const parts = L.parts || (L.parts = groups(WEIGHTS[L.wt], G, Og, K));
    for (let s = 0; s < batch; s++) {
      for (let g = 0; g < G; g++) {
        const xg = s * nin + g * Cg * HW;
        let k = 0;
        for (let oy = 0; oy < HO; oy++) {
          for (let ox = 0; ox < WO; ox++) {
            for (let c = 0; c < Cg; c++) {
              const xc = xg + c * HW;
              for (let i = 0; i < KH; i++) {
                const iy = oy * SH - PT + i * DH;
                if (iy < 0 || iy >= H) { for (let j = 0; j < KW; j++) cols[k++] = 0; continue; }
                const xr = xc + iy * Wd;
                for (let j = 0; j < KW; j++) {
                  const ix = ox * SW - PL + j * DW;
                  cols[k++] = ix >= 0 && ix < Wd ? x[xr + ix] : 0;
                }
              }
            }
          }
        }
        gemm(cols, 0, PO, K, parts[g], Og, y, s * n + g * Og * PO, 1, PO);
      }
    }
    V[L.o] = y;
  },
  convt(L, V, batch) {  // transposed convolution: every input pixel scatters into the output
    const x = V[L.a], P = WEIGHTS[L.wt], w = P.W, sc = P.S, bias = P.B;
    const C = L.C, H = L.H, Wd = L.Wd, G = L.G, Cg = C / G, Og = L.O / G;
    const KH = L.KH, KW = L.KW, SH = L.SH, SW = L.SW, PT = L.PT, PL = L.PL, DH = L.DH, DW = L.DW;
    const HO = L.HO, WO = L.WO, HW = H * Wd, PO = HO * WO, n = L.n, y = new Float32Array(batch * n);
    const acc = new Float64Array(n);
    for (let s = 0; s < batch; s++) {
      acc.fill(0);
      for (let ci = 0; ci < C; ci++) {
        const g = (ci / Cg) | 0, xc = (s * C + ci) * HW, f = sc ? sc[ci] : 1;
        for (let iy = 0; iy < H; iy++) {
          for (let ix = 0; ix < Wd; ix++) {
            const v = x[xc + iy * Wd + ix] * f;
            for (let o = 0; o < Og; o++) {
              const wb = (ci * Og + o) * KH * KW, ob = (g * Og + o) * PO;
              for (let i = 0; i < KH; i++) {
                const oy = iy * SH - PT + i * DH;
                if (oy < 0 || oy >= HO) continue;
                for (let j = 0; j < KW; j++) {
                  const ox = ix * SW - PL + j * DW;
                  if (ox >= 0 && ox < WO) acc[ob + oy * WO + ox] += v * w[wb + i * KW + j];
                }
              }
            }
          }
        }
      }
      for (let q = 0; q < n; q++) y[s * n + q] = acc[q] + (bias ? bias[(q / PO) | 0] : 0);
    }
    V[L.o] = y;
  },
  maxpool(L, V, batch) { pool(L, V, batch, true); },
  avgpool(L, V, batch) { pool(L, V, batch, false); },
  bmm(L, V, batch) {  // stacked matrix products of two runtime values
    const A = V[L.a], B = V[L.b], M = L.M, Kd = L.K, N = L.N, nl = L.nl, n = L.n, y = new Float32Array(batch * n);
    const acc = new Float64Array(N);
    if (!L.am) { L.am = positions(L.sh, L.sa, 0); L.bm = positions(L.sh, L.sb, 0); }
    for (let k = 0; k < batch; k++) {
      for (let l = 0; l < nl; l++) {
        const ab = k * L.na + L.am[l] * M * Kd, bb = k * L.nb + L.bm[l] * Kd * N, yb = k * n + l * M * N;
        for (let i = 0; i < M; i++) {
          acc.fill(0);
          for (let t = 0; t < Kd; t++) {
            const u = A[ab + i * Kd + t], r = bb + t * N;
            for (let j = 0; j < N; j++) acc[j] += u * B[r + j];
          }
          for (let j = 0; j < N; j++) y[yb + i * N + j] = acc[j];
        }
      }
    }
    V[L.o] = y;
  },
  attn(L, V, batch) {  // softmax(q k^T * scale [+ mask]) v over the last two axes
    const Q = V[L.q], Kx = V[L.k], Vx = V[L.v], nl = L.nl, Hq = L.Hq, G = L.G, Lq = L.Lq, Lk = L.Lk;
    const D = L.D, Dv = L.Dv, scale = L.scale, off = Lk - Lq, mask = L.m >= 0 ? V[L.m] : null, n = L.n;
    const y = new Float32Array(batch * n), sc = new Float64Array(Lk), acc = new Float64Array(Dv);
    for (let k = 0; k < batch; k++) {
      for (let l = 0; l < nl; l++) {
        const h = l % Hq, kl = G === 1 ? l : ((l - h) / Hq) * (Hq / G) + ((h / G) | 0);
        const qb = k * L.nq + l * Lq * D, kb = k * L.nk + kl * Lk * D, vb = k * L.nv + kl * Lk * Dv;
        const yb = k * n + l * Lq * Dv;
        for (let i = 0; i < Lq; i++) {
          let mx = -Infinity;
          for (let j = 0; j < Lk; j++) {
            let s = NEG;
            if (!L.causal || j <= i + off) {
              s = 0;
              for (let d = 0; d < D; d++) s += Q[qb + i * D + d] * Kx[kb + j * D + d];
              s *= scale;
            }
            if (mask) {
              const m = mask[i * Lk + j];
              if (L.mb) { if (m === 0) s = NEG; } else s = Math.max(s + m, NEG);
            }
            sc[j] = s;
            if (s > mx) mx = s;
          }
          let sum = 0;
          for (let j = 0; j < Lk; j++) { const e = Math.exp(sc[j] - mx); sc[j] = e; sum += e; }
          acc.fill(0);
          for (let j = 0; j < Lk; j++) {
            const p = sc[j] / sum, vr = vb + j * Dv;
            for (let d = 0; d < Dv; d++) acc[d] += p * Vx[vr + d];
          }
          for (let d = 0; d < Dv; d++) y[yb + i * Dv + d] = acc[d];
        }
      }
    }
    V[L.o] = y;
  },
  norm(L, V, batch) {  // LayerNorm / RMSNorm over `len` elements with stride `inner`
    const x = V[L.a], y = L.ip ? V[L.ip] : new Float32Array(batch * L.n), outer = batch * L.outer;
    const N = L.len, I = L.inner, per = L.n, eps = L.eps;
    const G = L.g >= 0 ? V[L.g] : null, B = L.b >= 0 ? V[L.b] : null;
    for (let o = 0; o < outer; o++) {
      for (let t = 0; t < I; t++) {
        const b = o * N * I + t, ps = b % per;
        let mean = 0, v2 = 0;
        if (!L.rms) { for (let k = 0; k < N; k++) mean += x[b + k * I]; mean /= N; }
        for (let k = 0; k < N; k++) { const d = x[b + k * I] - mean; v2 += d * d; }
        const r = 1 / Math.sqrt(v2 / N + eps);
        for (let k = 0; k < N; k++) {
          const i = b + k * I;
          let v = (x[i] - mean) * r;
          if (G) v *= G[L.gv ? k : ps + k * I];
          if (B) v += B[L.bv ? k : ps + k * I];
          y[i] = v;
        }
      }
    }
    V[L.o] = y;
  },
  softmax(L, V, batch) {
    const x = V[L.a], y = L.ip ? V[L.ip] : new Float32Array(batch * L.n), outer = batch * L.outer;
    const N = L.len, I = L.inner;
    for (let o = 0; o < outer; o++) {
      for (let t = 0; t < I; t++) {
        const b = o * N * I + t;
        let m = -Infinity, sum = 0;
        for (let k = 0; k < N; k++) { const v = x[b + k * I]; if (v > m) m = v; }
        for (let k = 0; k < N; k++) sum += Math.exp(x[b + k * I] - m);
        if (L.log) { const ls = m + Math.log(sum); for (let k = 0; k < N; k++) y[b + k * I] = x[b + k * I] - ls; }
        else for (let k = 0; k < N; k++) y[b + k * I] = Math.exp(x[b + k * I] - m) / sum;
      }
    }
    V[L.o] = y;
  },
  cumsum(L, V, batch) {
    const x = V[L.a], y = L.ip ? V[L.ip] : new Float32Array(batch * L.n), outer = batch * L.outer;
    const N = L.len, I = L.inner;
    for (let o = 0; o < outer; o++) {
      for (let t = 0; t < I; t++) {
        const b = o * N * I + t;
        let acc = 0;
        for (let k = 0; k < N; k++) { acc += x[b + k * I]; y[b + k * I] = acc; }
      }
    }
    V[L.o] = y;
  },
  reduce(L, V, batch) {  // over `len` elements with stride `inner`
    const x = V[L.a], outer = batch * L.outer, N = L.len, I = L.inner, m = L.m, y = new Float32Array(outer * I);
    for (let o = 0, q = 0; o < outer; o++) {
      for (let t = 0; t < I; t++, q++) {
        const b = o * N * I + t;
        let r;
        if (m === "sum" || m === "mean") {
          r = 0;
          for (let k = 0; k < N; k++) r += x[b + k * I];
          if (m === "mean") r /= N;
        } else if (m === "max" || m === "min") {
          r = m === "max" ? -Infinity : Infinity;
          for (let k = 0; k < N; k++) {
            const v = x[b + k * I];
            if (v !== v || (m === "max" ? v > r : v < r)) r = v;
            if (r !== r) break;
          }
        } else if (m === "prod") {
          r = 1;
          for (let k = 0; k < N; k++) r *= x[b + k * I];
        } else if (m === "var") {
          let mean = 0;
          for (let k = 0; k < N; k++) mean += x[b + k * I];
          mean /= N;
          r = 0;
          for (let k = 0; k < N; k++) { const d = x[b + k * I] - mean; r += d * d; }
          r /= N - L.dd;
        } else if (m === "lse") {
          let mx = -Infinity;
          for (let k = 0; k < N; k++) { const v = x[b + k * I]; if (v > mx || v !== v) mx = v; }
          if (!Number.isFinite(mx)) mx = 0;
          r = 0;
          for (let k = 0; k < N; k++) r += Math.exp(x[b + k * I] - mx);
          r = Math.log(r) + mx;
        } else if (m === "argmax" || m === "argmin") {
          let best = x[b];
          r = 0;
          for (let k = 1; k < N && best === best; k++) {
            const v = x[b + k * I];
            if (v !== v || (m === "argmax" ? v > best : v < best)) { best = v; r = k; }
          }
        } else if (m === "any") {
          r = 0;
          for (let k = 0; k < N; k++) if (x[b + k * I] !== 0) { r = 1; break; }
        } else {  // all
          r = 1;
          for (let k = 0; k < N; k++) if (x[b + k * I] === 0) { r = 0; break; }
        }
        y[q] = r;
      }
    }
    V[L.o] = y;
  },
  un(L, V, batch) {
    const x = V[L.a], n = batch * L.n, y = L.ip ? V[L.ip] : new Float32Array(n), p = L.p, q = L.q;
    switch (L.f) {
      case "relu": for (let i = 0; i < n; i++) { const v = x[i]; y[i] = v < 0 ? 0 : v; } break;
      case "leaky": for (let i = 0; i < n; i++) { const v = x[i]; y[i] = v > 0 ? v : v * p; } break;
      case "elu": for (let i = 0; i < n; i++) { const v = x[i]; y[i] = v > 0 ? v : p * Math.expm1(v); } break;
      case "tanh": for (let i = 0; i < n; i++) y[i] = Math.tanh(x[i]); break;
      case "sigmoid": for (let i = 0; i < n; i++) y[i] = 0.5 * (1 + Math.tanh(0.5 * x[i])); break;
      case "silu": for (let i = 0; i < n; i++) { const v = x[i]; y[i] = v * 0.5 * (1 + Math.tanh(0.5 * v)); } break;
      case "logsig":
        for (let i = 0; i < n; i++) { const v = x[i]; y[i] = Math.min(v, 0) - Math.log1p(Math.exp(-Math.abs(v))); }
        break;
      case "gelu": for (let i = 0; i < n; i++) { const v = x[i]; y[i] = 0.5 * v * (1 + erf(v * Math.SQRT1_2)); } break;
      case "gelu_tanh":
        for (let i = 0; i < n; i++) {
          const v = x[i];
          y[i] = 0.5 * v * (1 + Math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        }
        break;
      case "softplus":
        for (let i = 0; i < n; i++) {
          const v = x[i], b = p * v;
          y[i] = b > q ? v : (Math.max(b, 0) + Math.log1p(Math.exp(-Math.abs(b)))) / p;
        }
        break;
      case "clip": {
        const lo = p === null ? -Infinity : p, hi = q === null ? Infinity : q;
        for (let i = 0; i < n; i++) { const v = x[i]; y[i] = v < lo ? lo : v > hi ? hi : v; }
        break;
      }
      case "exp": for (let i = 0; i < n; i++) y[i] = Math.exp(x[i]); break;
      case "log": for (let i = 0; i < n; i++) y[i] = Math.log(x[i]); break;
      case "log1p": for (let i = 0; i < n; i++) y[i] = Math.log1p(x[i]); break;
      case "expm1": for (let i = 0; i < n; i++) y[i] = Math.expm1(x[i]); break;
      case "sqrt": for (let i = 0; i < n; i++) y[i] = Math.sqrt(x[i]); break;
      case "sin": for (let i = 0; i < n; i++) y[i] = Math.sin(x[i]); break;
      case "cos": for (let i = 0; i < n; i++) y[i] = Math.cos(x[i]); break;
      case "tan": for (let i = 0; i < n; i++) y[i] = Math.tan(x[i]); break;
      case "atan": for (let i = 0; i < n; i++) y[i] = Math.atan(x[i]); break;
      case "abs": for (let i = 0; i < n; i++) y[i] = Math.abs(x[i]); break;
      case "neg": for (let i = 0; i < n; i++) y[i] = -x[i]; break;
      case "sign": for (let i = 0; i < n; i++) y[i] = Math.sign(x[i]); break;
      case "floor": for (let i = 0; i < n; i++) y[i] = Math.floor(x[i]); break;
      case "ceil": for (let i = 0; i < n; i++) y[i] = Math.ceil(x[i]); break;
      case "trunc": for (let i = 0; i < n; i++) y[i] = Math.trunc(x[i]); break;
      case "recip": for (let i = 0; i < n; i++) y[i] = 1 / x[i]; break;
      case "erf": for (let i = 0; i < n; i++) y[i] = erf(x[i]); break;
      case "pows": for (let i = 0; i < n; i++) y[i] = Math.pow(x[i], p); break;
      case "round": { const s = Math.pow(10, p); for (let i = 0; i < n; i++) y[i] = rint(x[i] * s) / s; break; }
      case "not": for (let i = 0; i < n; i++) y[i] = x[i] === 0 ? 1 : 0; break;
      case "bool": for (let i = 0; i < n; i++) y[i] = x[i] !== 0 ? 1 : 0; break;
      case "isnan": for (let i = 0; i < n; i++) y[i] = x[i] !== x[i] ? 1 : 0; break;
      case "isinf": for (let i = 0; i < n; i++) y[i] = Math.abs(x[i]) === Infinity ? 1 : 0; break;
      case "isfinite": for (let i = 0; i < n; i++) y[i] = Number.isFinite(x[i]) ? 1 : 0; break;
      case "nan2num":
        for (let i = 0; i < n; i++) {
          const v = x[i];
          y[i] = v !== v ? p : v === Infinity ? q : v === -Infinity ? L.r : v;
        }
        break;
      default: throw new Error("unknown op " + L.f);
    }
    V[L.o] = y;
  },
  bin(L, V, batch) {
    const n = L.n, A = L.a, B = L.b, y = L.ip ? V[L.ip] : new Float32Array(batch * n);
    const fa = A.p === "f" && A.ns > 0, fb = B.p === "f" && B.ns > 0;  // runtime, in the output's layout
    if ((fa || A.p === "c") && (fb || B.p === "c")) {
      binary(L.f, y, 0, V[A.s], 0, fa ? 1 : 0, V[B.s], 0, fb ? 1 : 0, batch * n);
    } else {
      for (let k = 0; k < batch; k++) {
        const [a, ao] = flat(A, V, k, n, L.sh), [b, bo] = flat(B, V, k, n, L.sh);
        binary(L.f, y, k * n, a, ao, 1, b, bo, 1, n);
      }
    }
    V[L.o] = y;
  },
  where(L, V, batch) {
    const n = L.n, y = L.ip ? V[L.ip] : new Float32Array(batch * n);
    for (let k = 0; k < batch; k++) {
      const [c, co] = flat(L.c, V, k, n, L.sh), [a, ao] = flat(L.a, V, k, n, L.sh), [b, bo] = flat(L.b, V, k, n, L.sh);
      const yo = k * n;
      for (let i = 0; i < n; i++) y[yo + i] = c[co + i] !== 0 ? a[ao + i] : b[bo + i];
    }
    V[L.o] = y;
  },
  gather(L, V, batch) {  // y[i] = x[M[i]] per sample (M[i] < 0: the fill value)
    const x = V[L.a], n = L.n, nx = L.nx, fill = L.fill, y = new Float32Array(batch * n);
    let M = L.M;
    if (!M) {
      if (L.mk === "v") M = positions(L.sh, L.st, L.off);
      else if (L.mk === "p") {
        M = new Int32Array(n).fill(-1);
        const P = positions(L.ish, L.st, L.off);
        for (let i = 0; i < P.length; i++) M[P[i]] = i;
      } else M = i32(L.mo, n);
      L.M = M;
    }
    for (let k = 0; k < batch; k++) {
      const yo = k * n, xo = k * nx;
      for (let i = 0; i < n; i++) { const m = M[i]; y[yo + i] = m < 0 ? fill : x[xo + m]; }
    }
    V[L.o] = y;
  },
  concat(L, V, batch) {
    const n = L.n, outer = L.outer, tot = L.tot, y = new Float32Array(batch * n);
    for (let k = 0; k < batch; k++) {
      for (let o = 0; o < outer; o++) {
        let at = k * n + o * tot;
        for (const [s, ns, len] of L.parts) {
          const X = V[s], from = k * ns + o * len;
          for (let i = 0; i < len; i++) y[at + i] = X[from + i];
          at += len;
        }
      }
    }
    V[L.o] = y;
  },
  take(L, V, batch) {  // rows of a constant table; L.neg: negative ids count from the end
    const ids = V[L.a], T = V[L.t], R = L.R, E = L.E, cnt = batch * L.nid, y = new Float32Array(cnt * E);
    for (let i = 0; i < cnt; i++) {
      let id = ids[i];
      if (id < 0 && L.neg) id += R;
      if (!(id >= 0 && id < R) || id !== Math.floor(id)) {
        throw new RangeError(`index ${ids[i]} is not a row of a ${R}-row table`);
      }
      const src = id * E, dst = i * E;
      for (let e = 0; e < E; e++) y[dst + e] = T[src + e];
    }
    V[L.o] = y;
  },
};

/** Run the model. `x`: a flat, row-major Float32Array (or array) of batch * INPUT_SIZE numbers, or an
 *  array of rows. Returns a Float32Array of batch * OUTPUT_SIZE numbers. */
function predict(x) {
  if (Array.isArray(x) && x.length && typeof x[0] !== "number") x = x.flat(Infinity);
  if (!(x instanceof Float32Array)) x = Float32Array.from(x);
  if (x.length % INPUT_SIZE !== 0) {
    throw new RangeError(`expected a multiple of ${INPUT_SIZE} inputs (batch * INPUT_SIZE), got ${x.length}`);
  }
  const batch = x.length / INPUT_SIZE, V = K0.slice();
  V[0] = x;
  for (const L of SPEC) {
    RUN[L.op](L, V, batch);
    if (L.fr) for (const s of L.fr) V[s] = null;
  }
  const y = V[OUT];
  return y === x ? Float32Array.from(y) : y;
}
"""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _prod(shape: Any) -> int:
    out = 1
    for d in shape:
        out *= int(d)
    return out


def _strides(shape: Any) -> list:
    st, acc = [], 1
    for d in reversed(tuple(shape)):
        st.append(acc)
        acc *= int(d)
    return st[::-1]


def _axes(axis: Any, ndim: int) -> list:
    if isinstance(axis, (int, np.integer)):
        axis = (axis,)
    return sorted({int(a) % ndim for a in axis})


def _runs(axes: list) -> list:
    """Sorted axes -> contiguous runs ``[(start, stop)]``."""
    runs: list = []
    for a in axes:
        if runs and runs[-1][1] == a:
            runs[-1][1] = a + 1
        else:
            runs.append([a, a + 1])
    return [tuple(r) for r in runs]


def _bcast_strides(shape: tuple, out: tuple) -> list:
    """Element strides of a (right-aligned, broadcast) operand of ``shape`` inside ``out``."""
    full = (1,) * (len(out) - len(shape)) + tuple(shape)
    return [s if d == o and d != 1 else 0 for d, o, s in zip(full, out, _strides(full))]


def _positions(shape: Any, strides: Any, off: int) -> np.ndarray:
    """NumPy twin of the JavaScript ``positions``."""
    pos = np.full(tuple(shape), off, dtype=np.int64)
    for ax, (n, s) in enumerate(zip(shape, strides)):
        view = [1] * len(shape)
        view[ax] = n
        pos = pos + (np.arange(n, dtype=np.int64) * s).reshape(view)
    return pos.reshape(-1)


def _fit_view(m: np.ndarray) -> Optional[tuple]:
    """``(shape, strides, offset)`` whose positions are ``m`` (flat), splitting an axis in two where
    that is needed (repeat, tile); None when ``m`` is not such a strided view."""
    if m.size == 0:
        return None
    off = int(m.flat[0])
    shape: list = []
    strides: list = []
    for ax, n in enumerate(m.shape):
        if n == 1:
            shape.append(1)
            strides.append(0)
            continue
        line = m[tuple(slice(None) if k == ax else 0 for k in range(m.ndim))].astype(np.int64) - off
        i = np.arange(n)
        if np.array_equal(line, i * int(line[1])):
            shape.append(n)
            strides.append(int(line[1]))
            continue
        for r in range(2, n):
            if n % r == 0 and np.array_equal(line, (i // r) * int(line[r]) + (i % r) * int(line[1])):
                shape += [n // r, r]
                strides += [int(line[r]), int(line[1])]
                break
        else:
            return None
    if not np.array_equal(_positions(shape, strides, off), m.reshape(-1)):
        return None
    return shape, strides, off


def _fit_scatter(flat: np.ndarray, ps_in: tuple) -> Optional[tuple]:
    """For a map with holes (padding): ``(strides, offset)`` placing source element ``i`` at
    ``positions(ps_in, strides, offset)[i]``; None when the map is not that."""
    n_in = _prod(ps_in)
    where = np.nonzero(flat >= 0)[0]
    src = flat[where]
    if len(src) != n_in or len(np.unique(src)) != n_in:
        return None
    pos = np.empty(n_in, dtype=np.int64)
    pos[src] = where
    fit = _fit_view(pos.reshape(ps_in))
    if fit is None or list(fit[0]) != [int(d) for d in ps_in]:
        return None
    return fit[1], fit[2]


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def _evaluate(g: Any, spec: Any, dims: dict, batch: int) -> tuple:
    """Run the graph once on synthetic inputs: every value, and every node's resolved attributes."""
    from ._state import no_grad
    from .jit.graph import NULL_CTX, has_sym, resolve, resolve_function

    dtype = np.dtype(spec.dtype)
    shape = (batch,) + tuple(int(d) for d in spec.shape[1:])
    if dtype.kind == "f":
        x = np.random.default_rng(0).uniform(0.1, 1.0, size=shape).astype(dtype)
    else:
        x = np.zeros(shape, dtype=dtype)
    env: dict = {g.inputs[0]: x}
    for v, c in g.constants.items():
        env[v] = np.asarray(c)
    attrs: dict = {}
    with no_grad(), np.errstate(all="ignore"):
        for node in g.nodes:
            fn = node.fn if node.fn is not None else resolve_function(node.op)
            a = resolve(node.attrs, dims) if has_sym(node.attrs) else node.attrs
            attrs[node.output] = a
            env[node.output] = np.asarray(fn.forward(NULL_CTX, *[env[i] for i in node.inputs], **a))
    return env, attrs


# --------------------------------------------------------------------------- #
# lowering
# --------------------------------------------------------------------------- #
class _Lowering:
    """Lower an exported program to the interpreter's op list.

    Runtime values live in numbered slots (slot 0 is the input); each has a *batch axis*, which can
    move (a recurrent layer works time-major inside), and a per-sample shape: its shape without
    that axis. In JavaScript a value is ``batch`` per-sample blocks one after the other, so every
    op runs per sample. Views (reshape, flatten, ...) reuse their input's slot.
    """

    def __init__(self, prog: Any, quantize: Optional[str], target: str = "JavaScript") -> None:
        from .compiler.passes import optimize_graph
        from .jit.graph import Graph
        from .jit.tracer import RANDOM_OPS, Node

        g0 = prog.graph
        if len(g0.inputs) != 1 or len(g0.outputs) != 1:
            raise ChainError(f"the model must have one input and one output; this graph has {len(g0.inputs)} and "
                             f"{len(g0.outputs)}")
        spec = prog.inputs[0]
        shape = tuple(spec.shape)
        if not shape:
            raise ChainError("the input must be (batch, ...); got a scalar")
        if not all(isinstance(d, (int, np.integer)) for d in shape[1:]):
            raise ChainError(f"only the batch dimension may be dynamic; the input shape is {shape}")
        if np.dtype(spec.dtype).kind not in "biuf":
            raise ChainError(f"inputs of dtype {spec.dtype} are not supported")
        dims: dict = {}
        if isinstance(shape[0], (int, np.integer)):
            self.B = int(shape[0])
        else:
            self.B = _PROBE_BATCH
            dims[str(shape[0])] = _PROBE_BATCH
        if self.B < 1:
            raise ChainError("the program was exported with an empty batch")
        nodes = [Node(n.op, n.fn, list(n.inputs), dict(n.attrs), n.output, n.scope) for n in g0.nodes]
        g = Graph(nodes, g0.inputs, g0.outputs, g0.constants)
        g.input_types = [(s.dtype, len(s.shape)) for s in prog.inputs]
        g, _ = optimize_graph(g, ("cse", "fold_affine", "fuse_normalization"))
        rand = sorted({n.op for n in g.nodes if n.op in RANDOM_OPS})
        if rand:
            raise ChainError(f"random ops ({', '.join(rand)}) cannot be exported: the module would not match the model")
        self.g = g
        self.quantize = quantize
        self.target = target
        self.env, self.attrs = _evaluate(g, spec, dims, self.B)
        self.rt: dict = {g.inputs[0]: (0, 0)}  # value -> (slot, batch axis)
        self.cv: dict = {v: self.env[v] for v in g.constants}  # constant (or folded) values
        self.nslots = 1
        self.ops: list = []
        self.meta: list = []  # per op: (runtime slots read, slot it may overwrite)
        self.data = bytearray()
        self.consts: list = []
        self.const_slots: set = set()
        self.ccache: dict = {}
        self.weights: list = []
        self.wcache: dict = {}
        self.skip: set = set()
        self.consumers: dict = {}
        for i, n in enumerate(g.nodes):
            for v in n.inputs:
                self.consumers.setdefault(v, []).append(i)
        for node in g.nodes:
            if node.output in self.skip:
                continue
            if not any(v in self.rt for v in node.inputs):  # constant folding
                self.cv[node.output] = self.env[node.output]
                continue
            self._lower(node)
        out = g.outputs[0]
        if out not in self.rt:
            raise ChainError("the model's output does not depend on its input")
        self.out_slot, oba = self.rt[out]
        if oba != 0:
            raise ChainError(f"the model's output must have the batch on its first axis; its shape is "
                             f"{self.env[out].shape} with the batch on axis {oba}")
        self.input_shape = self._ps(g.inputs[0])
        self.output_shape = self._ps(out)
        self._plan_memory()

    # -- bookkeeping ------------------------------------------------------ #
    def _ps(self, v: int) -> tuple:
        shape, ba = self.env[v].shape, self.rt[v][1]
        return tuple(int(d) for d in shape[:ba] + shape[ba + 1:])

    def _new(self, v: int, ba: int, op: str = "") -> int:
        arr = self.env[v]
        if not 0 <= ba < arr.ndim or arr.shape[ba] != self.B:
            raise ChainError(f"{op}: its output (shape {arr.shape}) has no batch axis, so it would mix the samples "
                             "of a batch")
        if arr.dtype.kind not in "biuf":
            raise ChainError(f"{op}: values of dtype {arr.dtype} are not supported")
        s = self._slot()
        self.rt[v] = (s, ba)
        return s

    def _slot(self) -> int:
        self.nslots += 1
        return self.nslots - 1

    def _put(self, arr: np.ndarray) -> int:
        while len(self.data) % 4:
            self.data.append(0)
        off = len(self.data)
        arr = np.ascontiguousarray(arr)
        self.data.extend(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
        return off

    def _const_slot(self, arr: Any, key: Any = None) -> int:
        if key is not None and key in self.ccache:
            return self.ccache[key]
        a = np.asarray(arr, dtype=np.float32).reshape(-1)
        s = self._slot()
        self.consts.append([s, self._put(a), int(a.size)])
        self.const_slots.add(s)
        if key is not None:
            self.ccache[key] = s
        return s

    def _emit(self, entry: dict, reads: list, cand: Optional[int] = None) -> None:
        self.ops.append(entry)
        self.meta.append((list(reads), cand))

    def _weights(self, key: Any, w2d: np.ndarray, bias: Optional[np.ndarray]) -> int:
        if key in self.wcache:
            return self.wcache[key]
        w2d = np.ascontiguousarray(w2d, dtype=np.float32)
        e: dict = {"wn": int(w2d.size), "q": self.quantize == "int8", "sn": int(w2d.shape[0])}
        if e["q"]:
            q, scale = _chain.quantize_rows(w2d)
            e["w"], e["s"] = self._put(q), self._put(scale.astype(np.float32))
        else:
            e["w"], e["s"] = self._put(w2d), None
        if bias is None:
            e["b"], e["bn"] = None, 0
        else:
            b = np.asarray(bias, dtype=np.float32).reshape(-1)
            e["b"], e["bn"] = self._put(b), int(b.size)
        self.weights.append(e)
        self.wcache[key] = len(self.weights) - 1
        return self.wcache[key]

    def _per_sample_const(self, v: int, rank: int, ba: int, op: str) -> np.ndarray:
        """Constant ``v`` used with values of ``rank`` axes whose batch axis is ``ba``, without that axis."""
        arr = np.asarray(self.cv[v])
        pos = ba - (rank - arr.ndim)
        if pos >= 0:
            if arr.shape[pos] != 1:
                first = np.take(arr, [0], axis=pos)
                if arr.shape[pos] != self.B or not _same(arr, np.broadcast_to(first, arr.shape)):
                    raise ChainError(f"{op}: a constant of shape {arr.shape} differs between the samples of the batch")
            arr = np.take(arr, 0, axis=pos)
        return arr

    def _operand(self, v: int, rank: int, ba: int, ps_out: tuple, op: str) -> dict:
        """Descriptor of an operand of a broadcasting op (see ``flat`` in the runtime)."""
        if v in self.rt:
            slot, vps = self.rt[v][0], self._ps(v)
            ns = _prod(vps)
        else:
            arr = self._per_sample_const(v, rank, ba, op)
            vps = tuple(int(d) for d in arr.shape)
            slot, ns = self._const_slot(arr, ("bc", v, rank, ba)), 0
        if vps == tuple(ps_out):
            return {"s": slot, "ns": ns, "p": "f"}
        return {"s": slot, "ns": ns, "p": "c" if ns == 0 and _prod(vps) == 1 else "x",
                "st": _bcast_strides(vps, ps_out)}

    def _bcast(self, node: Any, operands: list) -> tuple:
        out = self.env[node.output]
        rank = out.ndim
        bas = {self.rt[v][1] + rank - self.env[v].ndim for v in operands if v in self.rt}
        if len(bas) != 1:
            raise ChainError(f"{node.op}: its inputs have the batch on different axes, so it would mix samples")
        ba = bas.pop()
        if not 0 <= ba < rank:
            raise ChainError(f"{node.op}: the batch axis is lost")
        ps_out = tuple(int(d) for d in out.shape[:ba] + out.shape[ba + 1:])
        return ba, ps_out, [self._operand(v, rank, ba, ps_out, node.op) for v in operands]

    # -- dispatch --------------------------------------------------------- #
    def _lower(self, node: Any) -> None:
        op = node.op
        if op in _UNARY:
            self._unary(node, _UNARY[op])
        elif op in _BINARY:
            self._binary(node, _BINARY[op])
        elif op in _REDUCE:
            self._reduce(node, _REDUCE[op])
        elif op in _VIEWS:
            self._view(node)
        elif op in _MOVES:
            self._move(node)
        elif op in _OTHER:
            getattr(self, "_op_" + op)(node)
        else:
            raise ChainError(f"op {op!r} is not supported by the {self.target} exporter; supported: "
                             f"{', '.join(sorted(SUPPORTED_OPS))}")

    # -- elementwise ------------------------------------------------------- #
    def _unary(self, node: Any, f: str, **params: Any) -> None:
        x = node.inputs[0]
        if x not in self.rt or any(v in self.rt for v in node.inputs[1:]):
            raise ChainError(f"{node.op} with a runtime parameter is not supported")
        slot, ba = self.rt[x]
        o = self._new(node.output, ba, node.op)
        self._emit({"op": "un", "f": f, "a": slot, "o": o, "n": _prod(self._ps(x)), **params}, [slot], slot)

    def _binary(self, node: Any, f: str) -> None:
        ba, ps, (a, b) = self._bcast(node, node.inputs[:2])
        o = self._new(node.output, ba, node.op)
        runtime = [d for d, v in zip((a, b), node.inputs) if v in self.rt]
        cand = next((d["s"] for d in runtime if d["p"] == "f"), None)
        self._emit({"op": "bin", "f": f, "a": a, "b": b, "o": o, "n": _prod(ps), "sh": list(ps)},
                   [d["s"] for d in runtime], cand)

    def _op_Where(self, node: Any) -> None:
        ba, ps, (c, a, b) = self._bcast(node, node.inputs)
        o = self._new(node.output, ba, node.op)
        runtime = [d for d, v in zip((c, a, b), node.inputs) if v in self.rt]
        cand = next((d["s"] for d in runtime if d["p"] == "f"), None)
        self._emit({"op": "where", "c": c, "a": a, "b": b, "o": o, "n": _prod(ps), "sh": list(ps)},
                   [d["s"] for d in runtime], cand)

    def _op_LeakyRelu(self, node: Any) -> None:
        self._unary(node, "leaky", p=float(self.attrs[node.output]["negative_slope"]))

    def _op_Elu(self, node: Any) -> None:
        self._unary(node, "elu", p=float(self.attrs[node.output]["alpha"]))

    def _op_Gelu(self, node: Any) -> None:
        self._unary(node, "gelu_tanh" if self.attrs[node.output].get("approximate") == "tanh" else "gelu")

    def _op_Softplus(self, node: Any) -> None:
        a = self.attrs[node.output]
        self._unary(node, "softplus", p=float(a["beta"]), q=float(a["threshold"]))

    def _op_Clip(self, node: Any) -> None:
        a = self.attrs[node.output]
        lo, hi = a.get("min"), a.get("max")
        self._unary(node, "clip", p=None if lo is None else float(lo), q=None if hi is None else float(hi))

    def _op_PowScalar(self, node: Any) -> None:
        self._unary(node, "pows", p=float(self.attrs[node.output]["exponent"]))

    def _op_Round(self, node: Any) -> None:
        self._unary(node, "round", p=int(self.attrs[node.output].get("decimals") or 0))

    def _op_NanToNum(self, node: Any) -> None:
        a, fi = self.attrs[node.output], np.finfo(np.float32)
        nan, pos, neg = a.get("nan"), a.get("posinf"), a.get("neginf")
        self._unary(node, "nan2num", p=float(nan or 0.0), q=float(fi.max if pos is None else pos),
                    r=float(fi.min if neg is None else neg))

    def _op_Cast(self, node: Any) -> None:
        kind = np.dtype(self.attrs[node.output]["dtype"]).kind
        if kind == "f":
            self._view(node)
        elif kind in "iu":
            self._unary(node, "trunc")
        elif kind == "b":
            self._unary(node, "bool")
        else:
            raise ChainError(f"Cast to {self.attrs[node.output]['dtype']} is not supported")

    _op_CastNoGrad = _op_Cast

    # -- reductions, softmax, normalization -------------------------------- #
    def _reduce(self, node: Any, mode: str) -> None:
        x = node.inputs[0]
        slot, ba = self.rt[x]
        nd = self.env[x].ndim
        a = self.attrs[node.output]
        if a.get("axis") is None:
            raise ChainError(f"{node.op} over every axis would mix the samples of a batch; reduce the per-sample axes")
        axes = _axes(a["axis"], nd)
        if ba in axes:
            raise ChainError(f"{node.op} over the batch axis would mix the samples of a batch")
        runs = _runs([ax - (ax > ba) for ax in axes])
        if len(runs) > 1 and mode in ("var", "lse", "argmax", "argmin"):
            raise ChainError(f"{node.op} over non-adjacent axes is not supported")
        ba_out = ba if a.get("keepdims") else ba - sum(1 for ax in axes if ax < ba)
        out = self._new(node.output, ba_out, node.op)
        shape, cur = list(self._ps(x)), slot
        for k, (p, q) in enumerate(reversed(runs)):  # the last run first: earlier axes keep their index
            outer, ln, inner = _prod(shape[:p]), _prod(shape[p:q]), _prod(shape[q:])
            shape = shape[:p] + [1] * (q - p) + shape[q:]
            dst = out if k == len(runs) - 1 else self._slot()
            self._emit({"op": "reduce", "m": mode, "a": cur, "o": dst, "n": outer * inner, "outer": outer, "len": ln,
                        "inner": inner, "dd": int(a.get("ddof") or 0)}, [cur])
            cur = dst

    def _axis_op(self, node: Any, op: str, **extra: Any) -> None:
        x = node.inputs[0]
        slot, ba = self.rt[x]
        axis = self.attrs[node.output].get("axis")
        if axis is None:
            raise ChainError(f"{node.op} over the flattened input would mix the samples of a batch")
        axis = int(axis) % self.env[x].ndim
        if axis == ba:
            raise ChainError(f"{node.op} over the batch axis would mix the samples of a batch")
        pa, ps = axis - (axis > ba), self._ps(x)
        o = self._new(node.output, ba, node.op)
        self._emit({"op": op, "a": slot, "o": o, "n": _prod(ps), "outer": _prod(ps[:pa]), "len": ps[pa],
                    "inner": _prod(ps[pa + 1:]), **extra}, [slot], slot)

    def _op_Softmax(self, node: Any) -> None:
        self._axis_op(node, "softmax", log=0)

    def _op_LogSoftmax(self, node: Any) -> None:
        self._axis_op(node, "softmax", log=1)

    def _op_Cumsum(self, node: Any) -> None:
        self._axis_op(node, "cumsum")

    def _norm(self, node: Any, rms: bool, names: list) -> None:
        x, *affine = node.inputs
        if x not in self.rt or any(v in self.rt for v in affine):
            raise ChainError(f"{node.op} with a runtime scale or shift is not supported")
        slot, ba = self.rt[x]
        rank = self.env[x].ndim
        a = self.attrs[node.output]
        axes = _axes(a["axis"], rank)
        if ba in axes:
            raise ChainError(f"{node.op} over the batch axis would mix the samples of a batch")
        runs = _runs([ax - (ax > ba) for ax in axes])
        if len(runs) != 1:
            raise ChainError(f"{node.op} over non-adjacent axes is not supported")
        (p, q), ps = runs[0], self._ps(x)
        outer, ln, inner = _prod(ps[:p]), _prod(ps[p:q]), _prod(ps[q:])
        o = self._new(node.output, ba, node.op)
        entry = {"op": "norm", "a": slot, "o": o, "n": _prod(ps), "outer": outer, "len": ln, "inner": inner,
                 "eps": float(a["eps"]), "rms": int(rms), "g": -1, "gv": 0, "b": -1, "bv": 0}
        for name, v in zip(names, affine):
            arr = self._per_sample_const(v, rank, ba, node.op)
            full = (1,) * (len(ps) - arr.ndim) + tuple(arr.shape)
            if inner == 1 and all(d == 1 for d in full[:p]) and tuple(full[p:]) == tuple(ps[p:]):
                entry[name], entry[name + "v"] = self._const_slot(arr, ("nv", v, rank, ba)), 1
            else:
                entry[name], entry[name + "v"] = self._const_slot(np.broadcast_to(arr, ps), ("nf", v, rank, ba)), 0
        self._emit(entry, [slot], slot)

    def _op_FusedLayerNorm(self, node: Any) -> None:
        a = self.attrs[node.output]
        self._norm(node, False, (["g"] if a.get("has_gamma") else []) + (["b"] if a.get("has_beta") else []))

    def _op_FusedRMSNorm(self, node: Any) -> None:
        self._norm(node, True, ["g"])

    # -- dense layers, convolutions, attention ---------------------------- #
    def _gemm(self, node: Any, x: int, key: Any, w2d: np.ndarray, bias: Optional[np.ndarray]) -> None:
        slot, ba = self.rt[x]
        if ba == self.env[x].ndim - 1:
            raise ChainError(f"{node.op} over the batch axis would mix the samples of a batch")
        out_dim, in_dim = w2d.shape
        o = self._new(node.output, ba, node.op)
        rows = _prod(self._ps(x)) // in_dim
        self._emit({"op": "gemm", "a": slot, "o": o, "n": rows * out_dim, "rows": rows, "I": int(in_dim),
                    "O": int(out_dim), "wt": self._weights(key, w2d, bias)}, [slot])

    def _op_Linear(self, node: Any) -> None:
        x, w, *b = node.inputs
        if x not in self.rt or w in self.rt or any(v in self.rt for v in b):
            raise ChainError("Linear needs constant weights")
        weight = np.asarray(self.cv[w], dtype=np.float32)
        if weight.ndim != 2:
            raise ChainError(f"Linear weight of shape {weight.shape} is not supported")
        bias = np.asarray(self.cv[b[0]], dtype=np.float32).reshape(-1) if b else None
        self._gemm(node, x, ("linear", w, b[0] if b else None), weight, bias)

    def _op_MatMul(self, node: Any) -> None:
        a, b = node.inputs
        if a in self.rt and b not in self.rt:
            rhs = np.asarray(self.cv[b], dtype=np.float32)
            if rhs.ndim != 2 or self.env[a].ndim < 2:
                raise ChainError(f"MatMul of shapes {self.env[a].shape} and {rhs.shape} is not supported")
            self._gemm(node, a, ("matmul", b), rhs.T, None)
            return
        if a not in self.rt:
            raise ChainError("MatMul with a constant left operand and a runtime right operand is not supported")
        (sa, baa), (sb, bab) = self.rt[a], self.rt[b]
        ra, rb, ro = self.env[a].ndim, self.env[b].ndim, self.env[node.output].ndim
        if ra < 3 or rb < 3 or baa >= ra - 2 or bab >= rb - 2 or baa + ro - ra != bab + ro - rb:
            raise ChainError("MatMul of two runtime values needs the batch on the same leading (stacking) axis of both")
        o = self._new(node.output, baa + ro - ra, node.op)
        pa, pb, po = self._ps(a), self._ps(b), self._ps(node.output)
        lead = po[:-2]
        self._emit({"op": "bmm", "a": sa, "b": sb, "o": o, "n": _prod(po), "M": pa[-2], "K": pa[-1], "N": pb[-1],
                    "nl": _prod(lead), "sh": list(lead), "sa": _bcast_strides(pa[:-2], lead),
                    "sb": _bcast_strides(pb[:-2], lead), "na": _prod(pa), "nb": _prod(pb)}, [sa, sb])

    def _fuse_bias(self, node: Any, channels: int) -> tuple:
        """``(output value, bias, bias value)``: absorbs a following per-channel ``Add`` of a constant."""
        out = node.output
        cons = self.consumers.get(out, [])
        if out in self.g.outputs or len(cons) != 1:
            return out, None, None
        nxt = self.g.nodes[cons[0]]
        if nxt.op != "Add" or len(nxt.inputs) != 2 or nxt.inputs[0] == nxt.inputs[1]:
            return out, None, None
        other = nxt.inputs[1] if nxt.inputs[0] == out else nxt.inputs[0]
        if other not in self.cv or self.env[nxt.output].shape != self.env[out].shape:
            return out, None, None
        c = np.asarray(self.cv[other])
        if c.ndim > 4 or (1,) * (4 - c.ndim) + tuple(c.shape) != (1, channels, 1, 1):
            return out, None, None
        self.skip.add(nxt.output)
        return nxt.output, c.reshape(channels).astype(np.float32), other

    def _conv_geometry(self, node: Any, weighted: bool = True) -> dict:
        x = node.inputs[0]
        if x not in self.rt or any(v in self.rt for v in node.inputs[1:]) or len(node.inputs) != 1 + weighted:
            raise ChainError(f"{node.op} needs constant weights" if weighted else f"{node.op} takes one input")
        slot, ba = self.rt[x]
        shape = self.env[x].shape
        if len(shape) != 4 or ba != 0:
            raise ChainError(f"{node.op} input must be (batch, channels, height, width); got {shape}")
        a = self.attrs[node.output]
        pt, _, pl, _ = (int(p) for p in a["padding"])
        geo = {"a": slot, "C": int(shape[1]), "H": int(shape[2]), "Wd": int(shape[3]), "PT": pt, "PL": pl,
               "SH": int(a["stride"][0]), "SW": int(a["stride"][1]), "HO": int(self.env[node.output].shape[2]),
               "WO": int(self.env[node.output].shape[3])}
        if "dilation" in a:
            geo.update(DH=int(a["dilation"][0]), DW=int(a["dilation"][1]), G=int(a["groups"]))
        return geo

    def _op_Conv2d(self, node: Any) -> None:
        geo = self._conv_geometry(node)
        w = np.asarray(self.cv[node.inputs[1]], dtype=np.float32)
        out_ch, _, kh, kw = w.shape
        out, bias, bkey = self._fuse_bias(node, out_ch)
        o = self._new(out, 0, node.op)
        wt = self._weights(("conv", node.inputs[1], bkey), w.reshape(out_ch, -1), bias)
        self._emit({"op": "conv", "o": o, "n": out_ch * geo["HO"] * geo["WO"], "wt": wt, "O": out_ch, "KH": kh,
                    "KW": kw, **geo}, [geo["a"]])

    def _op_ConvTranspose2d(self, node: Any) -> None:
        geo = self._conv_geometry(node)
        w = np.asarray(self.cv[node.inputs[1]], dtype=np.float32)
        cin, og, kh, kw = w.shape
        out_ch = og * geo["G"]
        out, bias, bkey = self._fuse_bias(node, out_ch)
        o = self._new(out, 0, node.op)
        wt = self._weights(("convt", node.inputs[1], bkey), w.reshape(cin, -1), bias)
        self._emit({"op": "convt", "o": o, "n": out_ch * geo["HO"] * geo["WO"], "wt": wt, "O": out_ch, "KH": kh,
                    "KW": kw, **geo}, [geo["a"]])

    def _pool(self, node: Any, op: str) -> None:
        geo = self._conv_geometry(node, weighted=False)
        kh, kw = (int(k) for k in self.attrs[node.output]["kernel_size"])
        o = self._new(node.output, 0, node.op)
        self._emit({"op": op, "o": o, "n": geo["C"] * geo["HO"] * geo["WO"], "KH": kh, "KW": kw, **geo}, [geo["a"]])

    def _op_MaxPool2d(self, node: Any) -> None:
        self._pool(node, "maxpool")

    def _op_AvgPool2d(self, node: Any) -> None:
        self._pool(node, "avgpool")

    def _op_Attention(self, node: Any) -> None:
        q, k, v, *mask = node.inputs
        if not all(t in self.rt for t in (q, k, v)):
            raise ChainError("Attention with constant queries, keys or values is not supported")
        rank = self.env[q].ndim
        bas = {self.rt[t][1] for t in (q, k, v)}
        if {self.env[t].ndim for t in (k, v)} != {rank} or len(bas) != 1:
            raise ChainError("Attention: queries, keys and values must have the batch on the same axis")
        ba = bas.pop()
        if ba >= rank - 2:
            raise ChainError("Attention over the batch axis would mix the samples of a batch")
        pq, pk, pv = self._ps(q), self._ps(k), self._ps(v)
        lq, lk = pq[:-2], pk[:-2]
        if pv[:-1] != pk[:-1] or pq[-1] != pk[-1]:
            raise ChainError(f"Attention: inconsistent shapes {pq}, {pk}, {pv}")
        if lq == lk:
            groups = 1
        elif ba != rank - 3 and len(lq) == len(lk) and lq[:-1] == lk[:-1] and lk[-1] and lq[-1] % lk[-1] == 0:
            groups = lq[-1] // lk[-1]  # grouped-query attention: several query heads share a key/value head
        else:
            raise ChainError(f"Attention with query / key leading shapes {lq} and {lk} is not supported")
        a = self.attrs[node.output]
        o = self._new(node.output, ba, node.op)
        entry = {"op": "attn", "q": self.rt[q][0], "k": self.rt[k][0], "v": self.rt[v][0], "o": o,
                 "n": _prod(self._ps(node.output)), "nl": _prod(lq), "Hq": int(lq[-1]) if lq else 1, "G": groups,
                 "Lq": pq[-2], "Lk": pk[-2], "D": pq[-1], "Dv": pv[-1], "scale": float(a["scale"]),
                 "causal": int(bool(a["causal"])), "m": -1, "mb": 0, "nq": _prod(pq), "nk": _prod(pk),
                 "nv": _prod(pv)}
        if mask:
            if mask[0] in self.rt:
                raise ChainError("Attention with a runtime mask is not supported; use a constant mask")
            arr = self._per_sample_const(mask[0], rank, ba, "Attention")
            if any(d != 1 for d in arr.shape[:-2]):
                raise ChainError("Attention: only masks shared by every head, of shape (Lq, Lk), are supported")
            m2 = np.broadcast_to(arr.reshape(arr.shape[-2:]) if arr.ndim >= 2 else arr, (pq[-2], pk[-2]))
            entry["m"], entry["mb"] = self._const_slot(m2), int(arr.dtype == np.bool_)
        self._emit(entry, [self.rt[t][0] for t in (q, k, v)])

    # -- shapes and data movement ------------------------------------------ #
    def _view(self, node: Any) -> None:
        x = node.inputs[0]
        if x not in self.rt or any(v in self.rt for v in node.inputs[1:]):
            raise ChainError(f"{node.op} with a runtime shape is not supported")
        slot, ba = self.rt[x]
        shape, out = self.env[x].shape, self.env[node.output].shape
        a, op = self.attrs[node.output], node.op
        if op == "ExpandDims":
            new = set(_axes(a["axis"], len(out)))
            bo = [j for j in range(len(out)) if j not in new][ba]
        elif op == "Squeeze":
            axis = a.get("axis")
            gone = {j for j, d in enumerate(shape) if d == 1} if axis is None else set(_axes(axis, len(shape)))
            if ba in gone:
                raise ChainError("Squeeze removes the batch axis")
            bo = ba - sum(1 for j in gone if j < ba)
        elif op == "Flatten":
            s, e = int(a["start_dim"]) % len(shape), int(a["end_dim"]) % len(shape)
            if s <= ba <= e and s != e:
                raise ChainError("Flatten merges the batch axis with other axes; flatten from axis 1 (start_dim=1)")
            bo = ba - (e - s) if ba > e else ba
        elif op == "Unflatten":
            d = int(a["dim"]) % len(shape)
            if d == ba:
                raise ChainError("Unflatten splits the batch axis")
            bo = ba + len(tuple(a["sizes"])) - 1 if d < ba else ba
        elif op == "Reshape":
            bo = self._reshape_batch(shape, ba, out)
        else:  # Identity, StopGradient, Copy, Cast to a float type
            bo = ba
        if not 0 <= bo < len(out) or out[bo] != self.B:
            raise ChainError(f"{op} {shape} -> {out} loses the batch axis")
        self.rt[node.output] = (slot, bo)

    def _reshape_batch(self, shape: tuple, ba: int, out: tuple) -> int:
        pre, acc = _prod(shape[:ba]), 1
        for j, d in enumerate(out):
            if acc == pre and d == self.B:
                return j
            acc *= int(d)
        raise ChainError(f"Reshape {shape} -> {out} merges the batch axis with other axes; keep the batch "
                         "dimension (e.g. x.reshape(x.shape[0], ...))")

    def _find_batch(self, node: Any, res: np.ndarray, ba: int, n_in: int) -> int:
        cands = [j for j, d in enumerate(res.shape) if d == self.B]
        if self.B == 1:  # a single sample shows nothing: keep the batch where it was
            if node.op == "Transpose":
                return [int(t) % res.ndim for t in self.attrs[node.output]["axes"]].index(ba)
            if ba in cands and res.ndim == self.env[node.inputs[0]].ndim:
                return ba
            if cands:
                return cands[0]
        for j in cands:
            m = np.moveaxis(res, j, 0)
            hole = m[0] == 0
            if all(np.array_equal(m[k] == 0, hole) and np.array_equal(np.where(hole, 0, m[k] - k * n_in),
                                                                       np.where(hole, 0, m[0]))
                   for k in range(1, self.B)):
                return j
        raise ChainError(f"{node.op} mixes the samples of a batch (output shape {self.env[node.output].shape})")

    def _move(self, node: Any) -> None:
        """Data movement, compiled from what the op does to an input holding element indices."""
        from .jit.graph import NULL_CTX, resolve_function

        x = node.inputs[0]
        if x not in self.rt or any(v in self.rt for v in node.inputs[1:]):
            raise ChainError(f"{node.op} with a runtime index or shape is not supported")
        slot, ba = self.rt[x]
        ps_in = self._ps(x)
        n_in = _prod(ps_in)
        base = np.arange(1, n_in + 1, dtype=np.float64).reshape(ps_in)
        probe = np.moveaxis(np.stack([base + k * n_in for k in range(self.B)]), 0, ba)
        attrs, fill = dict(self.attrs[node.output]), 0.0
        if node.op == "Pad":
            fill, attrs["value"] = float(attrs["value"]), 0
        fn = node.fn if node.fn is not None else resolve_function(node.op)
        res = np.asarray(fn.forward(NULL_CTX, probe, *[self.cv[v] for v in node.inputs[1:]], **attrs),
                         dtype=np.float64)
        if res.shape != self.env[node.output].shape:
            raise ChainError(f"{node.op}: could not trace where its elements come from")
        ba_out = self._find_batch(node, res, ba, n_in)
        flat = np.moveaxis(res, ba_out, 0)[0].astype(np.int64).reshape(-1) - 1  # source index; -1: fill
        if flat.size == n_in and np.array_equal(flat, np.arange(n_in)):  # nothing moves: a view
            self.rt[node.output] = (slot, ba_out)
            return
        o = self._new(node.output, ba_out, node.op)
        entry = {"op": "gather", "a": slot, "o": o, "n": int(flat.size), "nx": n_in, "fill": fill}
        ps_out = self._ps(node.output)
        holes = bool((flat < 0).any())
        fit = None if holes else _fit_view(flat.reshape(ps_out))
        scatter = _fit_scatter(flat, ps_in) if holes else None
        if fit is not None:
            entry.update(mk="v", sh=fit[0], st=fit[1], off=fit[2])
        elif scatter is not None:
            entry.update(mk="p", ish=list(ps_in), st=scatter[0], off=scatter[1])
        else:
            entry.update(mk="e", mo=self._put(flat.astype("<i4")))
        self._emit(entry, [slot])

    def _op_GetItem(self, node: Any) -> None:
        x, *idx = node.inputs
        if x in self.rt and not any(v in self.rt for v in idx):
            self._move(node)
            return
        spec = tuple(tuple(s) for s in self.attrs[node.output]["spec"])
        if x in self.rt or len(idx) != 1 or spec != (("t", 0),):
            raise ChainError("indexing with runtime indices is only supported as an embedding lookup (table[ids])")
        ids = idx[0]
        if self.env[ids].dtype.kind not in "iu":
            raise ChainError("embedding indices must be integers")
        table = np.asarray(self.cv[x])
        rows, width = int(table.shape[0]), _prod(table.shape[1:])
        slot, ba = self.rt[ids]
        o = self._new(node.output, ba, node.op)
        nid = _prod(self._ps(ids))
        self._emit({"op": "take", "a": slot, "o": o, "n": nid * width, "t": self._const_slot(table, ("table", x)),
                    "R": rows, "E": width, "nid": nid, **({} if self.attrs[node.output].get("lookup") else {"neg": 1})},
                   [slot])

    def _op_Concatenate(self, node: Any) -> None:
        out = self.env[node.output]
        rank = out.ndim
        axis = int(self.attrs[node.output]["axis"]) % rank
        bas = {self.rt[v][1] for v in node.inputs if v in self.rt}
        if len(bas) != 1:
            raise ChainError("Concatenate: its inputs have the batch on different axes")
        ba = bas.pop()
        if axis == ba:
            raise ChainError("Concatenate along the batch axis would mix the samples of a batch")
        pa = axis - (axis > ba)
        o = self._new(node.output, ba, node.op)
        ps_out = self._ps(node.output)
        inner = _prod(ps_out[pa + 1:])
        parts, reads = [], []
        for v in node.inputs:
            if v in self.rt:
                s, vps = self.rt[v][0], self._ps(v)
                ns = _prod(vps)
                reads.append(s)
            else:
                arr = self._per_sample_const(v, rank, ba, node.op)
                vps, ns = arr.shape, 0
                s = self._const_slot(arr, ("cat", v, rank, ba))
            parts.append([s, ns, int(vps[pa]) * inner])
        self._emit({"op": "concat", "o": o, "n": _prod(ps_out), "outer": _prod(ps_out[:pa]),
                    "tot": int(ps_out[pa]) * inner, "parts": parts}, reads)

    # -- memory ----------------------------------------------------------- #
    def _plan_memory(self) -> None:
        """Free every slot after its last read; let elementwise ops overwrite a dead input."""
        last: dict = {}
        for i, (reads, _) in enumerate(self.meta):
            for s in reads:
                last[s] = i
        last[self.out_slot] = len(self.ops)
        for i, (entry, (reads, cand)) in enumerate(zip(self.ops, self.meta)):
            if cand is not None and cand != 0 and cand not in self.const_slots and last.get(cand) == i:
                entry["ip"] = cand
            free = sorted({s for s in reads if last.get(s) == i and s not in self.const_slots})
            if free:
                entry["fr"] = free

    def describe(self) -> str:
        names = {"gemm": "dense", "conv": "conv", "convt": "transposed conv", "maxpool": "max pool",
                 "avgpool": "avg pool", "attn": "attention", "norm": "norm", "take": "embedding", "bmm": "matmul"}
        counts = Counter(names[e["op"]] for e in self.ops if e["op"] in names)
        layers = ", ".join(f"{n} {k}" for k, n in counts.most_common())
        return f"{len(self.ops)} ops" + (f" ({layers})" if layers else "")


def _load(model: Any, example_inputs: Any) -> Any:
    from . import deploy

    if isinstance(model, (deploy.ExportedProgram, str, bytes)) or hasattr(model, "__fspath__"):
        return _chain._program(model)
    if example_inputs is None:
        return _chain._program(model)  # raises the "pass example_inputs" error
    try:  # a dynamic batch lets the lowering see which axis is the batch
        return deploy.export(model, example_inputs, dynamic_batch=True)
    except Exception:  # noqa: BLE001 - some models only trace with a fixed batch
        return deploy.export(model, example_inputs)


def to_javascript(model: Any, example_inputs: Any = None, path: Optional[str] = None, *,
                  quantize: Optional[str] = None, module: str = "esm", name: str = "model") -> str:
    """JavaScript source that runs ``model`` with no dependencies; also written to ``path`` if given.

    ``model`` is an ``.axm`` path or bytes, an ``ExportedProgram``, or a model plus
    ``example_inputs`` (one batch; it is exported with a dynamic batch). Supported: MLPs, CNNs
    (1-D and 2-D convolutions, transposed convolutions, pooling, BatchNorm), residual and other
    branching graphs, LayerNorm / RMSNorm / GroupNorm, attention and Transformer encoders,
    embeddings, recurrent layers, and the elementwise math, reductions and reshapes between them
    (the module docstring has the list). Anything else, and any op that would mix the samples of a
    batch, raises ``ChainError`` with the reason.

    ``quantize="int8"`` stores dense and convolution weights as int8 with per-output-row scales
    (about 4x smaller). ``module="esm"`` (default) writes ``export`` statements, for browsers
    (``<script type="module">``), Node (``.mjs``), Deno and Bun; ``"cjs"`` writes
    ``module.exports`` for ``require``.

    The module exports ``predict(x)`` (flat row-major input of ``batch * INPUT_SIZE`` numbers, or
    an array of rows; returns a ``Float32Array`` of ``batch * OUTPUT_SIZE``), ``INPUT_SHAPE``,
    ``INPUT_SIZE``, ``OUTPUT_SHAPE``, ``OUTPUT_SIZE`` and ``QUANTIZED``. Values are stored as
    float32 and sums run in double precision, so outputs match the float32 model to about 1e-5
    relative. Integer outputs (``argmax``) come back as whole numbers in the ``Float32Array``.
    """
    if quantize not in (None, "int8"):
        raise ValueError(f"quantize must be None or 'int8', got {quantize!r}")
    if module not in ("esm", "cjs"):
        raise ValueError(f"module must be 'esm' or 'cjs', got {module!r}")
    low = _Lowering(_load(model, example_inputs), quantize)
    data = bytes(low.data)
    js = {"separators": (",", ":")}
    names = ["predict", "INPUT_SHAPE", "INPUT_SIZE", "OUTPUT_SHAPE", "OUTPUT_SIZE", "QUANTIZED"]
    head = (f"// {name}: generated by Axyvora ML {__version__}. {low.describe()}; input "
            f"{list(low.input_shape)} -> output {list(low.output_shape)} per sample"
            f"{', int8 weights' if quantize else ''}, {len(data):,} bytes of weights.\n"
            "// No dependencies: browsers, Node, Deno, Bun. predict(x) takes batch * INPUT_SIZE numbers.\n"
            '"use strict";\n'
            f"const INPUT_SHAPE = {json.dumps(list(low.input_shape))};\n"
            f"const INPUT_SIZE = {_prod(low.input_shape)};\n"
            f"const OUTPUT_SHAPE = {json.dumps(list(low.output_shape))};\n"
            f"const OUTPUT_SIZE = {_prod(low.output_shape)};\n"
            f"const QUANTIZED = {'true' if quantize else 'false'};\n"
            f"const SLOTS = {low.nslots};\n"
            f"const OUT = {low.out_slot};\n"
            f"const WTS = {json.dumps(low.weights, **js)};\n"
            f"const CONSTS = {json.dumps(low.consts, **js)};\n"
            f"const SPEC = {json.dumps(low.ops, **js)};\n"
            f'const DATA = "{base64.b64encode(data).decode("ascii")}";\n')
    tail = (f"export {{ {', '.join(names)} }};\n" if module == "esm"
            else f"module.exports = {{ {', '.join(names)} }};\n")
    source = head + _RUNTIME + tail
    if path is not None:
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:  # the same bytes on every OS
            f.write(source)
        os.replace(tmp, path)
    return source
