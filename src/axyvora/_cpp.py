"""Generate a self-contained C++17 header that runs a model: no dependencies beyond the standard library.

The model is lowered the way :func:`axyvora._javascript.to_javascript` lowers it, with the same coverage
and the same refusals. The graph compiler simplifies the exported graph (common subexpressions,
BatchNorm folded into the preceding convolution or dense layer, LayerNorm / RMSNorm fused), every
value keeps track of its batch axis, and each data-movement op is compiled from what it does into a
strided view, a scatter or an index map. The header is plain C++:

* ``predict(x)``, which is thread-safe, and ``Session``, which keeps its buffers between calls (use
  one per thread). The batch size is free at run time;
* the program as straight-line code: one call per op (dense, convolution, attention, norm, ...) or
  one loop nest (elementwise math with broadcasting, data movement). Sizes and strides are
  literals, so the compiler sees every loop bound;
* buffers assigned ahead of time from the program's liveness. An intermediate reuses the memory of
  values that died before it is written, an elementwise op overwrites its input when nothing reads
  that input later, and the last op writes straight into the caller's output;
* weights as ``constexpr`` arrays of exact float32 literals, or int8 with one float32 scale per
  output row (``quantize="int8"``).

Dense layers, convolutions (im2col; a 1x1 convolution reads its input directly), stacked matrix
products and attention share one register-tiled matrix product that sums in float32, as BLAS does.
Normalization statistics, softmax, reductions, average pooling and transposed convolutions sum in
double precision.
"""

from __future__ import annotations

import os
import re
from typing import Any, Optional

import numpy as np

from ._chain import ChainError
from ._javascript import _load, _Lowering, _positions, _prod, _strides
from ._version import __version__

_KEYWORDS = frozenset("""
alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t class compl
concept const consteval constexpr constinit const_cast continue co_await co_return co_yield decltype default delete
do double dynamic_cast else enum explicit export extern false float for friend goto if import inline int long module
mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public register
reinterpret_cast requires return short signed sizeof static static_assert static_cast struct switch template this
thread_local throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while xor
xor_eq std
""".split())

_UNARY = {
    "relu": "v < 0.f ? 0.f : v",
    "tanh": "std::tanh(v)",
    "sigmoid": "0.5f * (1.f + std::tanh(0.5f * v))",
    "silu": "v * 0.5f * (1.f + std::tanh(0.5f * v))",
    "logsig": "std::min(v, 0.f) - std::log1p(std::exp(-std::abs(v)))",
    "gelu": "0.5f * v * (1.f + std::erf(v * 0.707106781f))",
    "gelu_tanh": "0.5f * v * (1.f + std::tanh(0.797884561f * (v + 0.044715f * v * v * v)))",
    "exp": "std::exp(v)", "log": "std::log(v)", "log1p": "std::log1p(v)", "expm1": "std::expm1(v)",
    "sqrt": "std::sqrt(v)", "sin": "std::sin(v)", "cos": "std::cos(v)", "tan": "std::tan(v)", "atan": "std::atan(v)",
    "abs": "std::abs(v)", "neg": "-v", "sign": "v > 0.f ? 1.f : v < 0.f ? -1.f : v", "floor": "std::floor(v)",
    "ceil": "std::ceil(v)", "trunc": "std::trunc(v)", "recip": "1.f / v", "erf": "std::erf(v)",
    "not": "v == 0.f ? 1.f : 0.f", "bool": "v != 0.f ? 1.f : 0.f", "isnan": "std::isnan(v) ? 1.f : 0.f",
    "isinf": "std::isinf(v) ? 1.f : 0.f", "isfinite": "std::isfinite(v) ? 1.f : 0.f",
}
_BINARY = {
    "add": "a + b", "sub": "a - b", "mul": "a * b", "div": "a / b", "pow": "std::pow(a, b)", "max": "maximum(a, b)",
    "min": "minimum(a, b)", "fdiv": "std::floor(a / b)", "mod": "pymod(a, b)", "eq": "a == b ? 1.f : 0.f",
    "ne": "a != b ? 1.f : 0.f", "gt": "a > b ? 1.f : 0.f", "ge": "a >= b ? 1.f : 0.f", "lt": "a < b ? 1.f : 0.f",
    "le": "a <= b ? 1.f : 0.f", "and": "a != 0.f && b != 0.f ? 1.f : 0.f", "or": "a != 0.f || b != 0.f ? 1.f : 0.f",
    "xor": "(a != 0.f) != (b != 0.f) ? 1.f : 0.f",
}
_REDUCE = {"sum": "Sum", "mean": "Mean", "max": "Max", "min": "Min", "prod": "Prod", "var": "Var", "lse": "Lse",
           "argmax": "ArgMax", "argmin": "ArgMin", "any": "Any", "all": "All"}

_RUNTIME = r"""
using idx = std::ptrdiff_t;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kNeg = -std::numeric_limits<float>::max();  // what masked attention scores are set to

#if defined(__AVX__) || defined(__aarch64__) || defined(_M_ARM64)
constexpr int kTile = 16;  // columns of a register tile: 4 rows x 16 floats of accumulators
#else
constexpr int kTile = 8;  // 16 SSE registers: a narrower tile keeps the accumulators in registers
#endif

// What a matrix product does with each sum: times the column / row scale, plus the column / row bias.
struct Epilogue {
  const float* col_scale = nullptr;
  const float* col_bias = nullptr;
  const float* row_scale = nullptr;
  const float* row_bias = nullptr;
};

// R rows of A (row stride K) times W columns of B (row stride N) into C (row stride N), with float sums in
// registers. m and n are the tile's first row and column, for the epilogue.
template <int R, int W, class TA, class TB>
inline void tile(idx N, idx K, const TA* A, const TB* B, float* C, idx m, idx n, const Epilogue& e) {
  float acc[R][W] = {};
  for (idx k = 0; k < K; ++k) {
    float b[W];
    for (int j = 0; j < W; ++j) b[j] = static_cast<float>(B[k * N + j]);
    for (int r = 0; r < R; ++r) {
      const float a = static_cast<float>(A[r * K + k]);
      for (int j = 0; j < W; ++j) acc[r][j] += a * b[j];
    }
  }
  for (int r = 0; r < R; ++r) {
    for (int j = 0; j < W; ++j) {
      float v = acc[r][j];
      if (e.col_scale) v *= e.col_scale[n + j];
      if (e.row_scale) v *= e.row_scale[m + r];
      if (e.col_bias) v += e.col_bias[n + j];
      if (e.row_bias) v += e.row_bias[m + r];
      C[r * N + j] = v;
    }
  }
}

// Columns [n, n + W) of C, every row.
template <int W, class TA, class TB>
inline void panel(idx M, idx N, idx K, const TA* A, const TB* B, float* C, idx n, const Epilogue& e) {
  // The tail is M % 4 rather than whatever M - m is left after the loop: with M known, GCC 15 otherwise
  // follows the unreachable tail cases past the end of A and the row bias and warns (-Warray-bounds).
  const idx rest = M % 4, m = M - rest;
  for (idx i = 0; i < m; i += 4) tile<4, W>(N, K, A + i * K, B + n, C + i * N + n, i, n, e);
  const TA* a = A + m * K;
  float* c = C + m * N + n;
  switch (rest) {
    case 3: tile<3, W>(N, K, a, B + n, c, m, n, e); break;
    case 2: tile<2, W>(N, K, a, B + n, c, m, n, e); break;
    case 1: tile<1, W>(N, K, a, B + n, c, m, n, e); break;
    default: break;
  }
}

// C = A B with A M x K, B K x N and C M x N, all dense and row-major. A column panel of B stays in cache
// while every row of A goes past it.
template <class TA, class TB>
inline void matmul(idx M, idx N, idx K, const TA* A, const TB* B, float* C, const Epilogue& e) {
  idx n = 0;
  for (; n + kTile <= N; n += kTile) panel<kTile>(M, N, K, A, B, C, n, e);
  if (kTile > 8 && n + 8 <= N) {
    panel<8>(M, N, K, A, B, C, n, e);
    n += 8;
  }
  if (n + 4 <= N) {
    panel<4>(M, N, K, A, B, C, n, e);
    n += 4;
  }
  for (; n < N; ++n) panel<1>(M, N, K, A, B, C, n, e);
}

// y[r][o] = sum_i x[r][i] w[i][o] (times scale[o]) + bias[o]: w is stored in x out.
template <class T>
inline void dense(const float* x, idx rows, idx nin, idx nout, const T* w, const float* scale, const float* bias,
                  float* y) {
  matmul(rows, nout, nin, x, w, y, Epilogue{scale, bias, nullptr, nullptr});
}

// The geometry of a 2-D convolution or pooling window, NCHW.
struct Conv {
  idx C, H, W, O, G, KH, KW, SH, SW, PT, PL, DH, DW, HO, WO;
};

inline bool pointwise(const Conv& g) {
  return g.KH == 1 && g.KW == 1 && g.SH == 1 && g.SW == 1 && g.PT == 0 && g.PL == 0 && g.HO == g.H && g.WO == g.W;
}

// The patches of one group of one sample as a (Cg * KH * KW) x (HO * WO) matrix.
inline void im2col(const float* x, const Conv& g, idx channels, float* cols) {
  const idx plane = g.HO * g.WO;
  float* row = cols;
  for (idx c = 0; c < channels; ++c) {
    const float* xc = x + c * g.H * g.W;
    for (idx i = 0; i < g.KH; ++i) {
      for (idx j = 0; j < g.KW; ++j, row += plane) {
        const idx dx = j * g.DW - g.PL;
        for (idx oy = 0; oy < g.HO; ++oy) {
          float* r = row + oy * g.WO;
          const idx iy = oy * g.SH - g.PT + i * g.DH;
          if (iy < 0 || iy >= g.H) {
            std::fill(r, r + g.WO, 0.f);
            continue;
          }
          const float* xr = xc + iy * g.W;
          for (idx ox = 0; ox < g.WO; ++ox) {
            const idx ix = ox * g.SW + dx;
            r[ox] = ix >= 0 && ix < g.W ? xr[ix] : 0.f;
          }
        }
      }
    }
  }
}

// w: O x (C / G * KH * KW), the rows of each group one after the other. cols: scratch for im2col.
template <class T>
inline void conv2d(const float* x, idx batch, const Conv& g, const T* w, const float* scale, const float* bias,
                   float* y, float* cols) {
  const idx cg = g.C / g.G, og = g.O / g.G, k = cg * g.KH * g.KW, plane = g.HO * g.WO, hw = g.H * g.W;
  const idx nin = g.C * hw, n = g.O * plane;
  const bool direct = pointwise(g);
  for (idx s = 0; s < batch; ++s) {
    for (idx q = 0; q < g.G; ++q) {
      const float* xg = x + s * nin + q * cg * hw;
      if (!direct) im2col(xg, g, cg, cols);
      matmul(og, plane, k, w + q * og * k, direct ? xg : cols, y + s * n + q * og * plane,
             Epilogue{nullptr, nullptr, scale ? scale + q * og : nullptr, bias ? bias + q * og : nullptr});
    }
  }
}

// Every input pixel scatters into the output. w: C x (O / G * KH * KW); acc: scratch for one sample.
template <class T>
inline void conv_transpose2d(const float* x, idx batch, const Conv& g, const T* w, const float* scale,
                             const float* bias, float* y, double* acc) {
  const idx cg = g.C / g.G, og = g.O / g.G, hw = g.H * g.W, plane = g.HO * g.WO, n = g.O * plane;
  const idx kk = g.KH * g.KW;
  for (idx s = 0; s < batch; ++s) {
    std::fill(acc, acc + n, 0.0);
    for (idx ci = 0; ci < g.C; ++ci) {
      const idx q = ci / cg;
      const float* xc = x + (s * g.C + ci) * hw;
      const double f = scale ? scale[ci] : 1.0;
      for (idx iy = 0; iy < g.H; ++iy) {
        for (idx ix = 0; ix < g.W; ++ix) {
          const double v = xc[iy * g.W + ix] * f;
          for (idx o = 0; o < og; ++o) {
            const T* wb = w + (ci * og + o) * kk;
            double* ob = acc + (q * og + o) * plane;
            for (idx i = 0; i < g.KH; ++i) {
              const idx oy = iy * g.SH - g.PT + i * g.DH;
              if (oy < 0 || oy >= g.HO) continue;
              for (idx j = 0; j < g.KW; ++j) {
                const idx ox = ix * g.SW - g.PL + j * g.DW;
                if (ox >= 0 && ox < g.WO) ob[oy * g.WO + ox] += v * static_cast<double>(wb[i * g.KW + j]);
              }
            }
          }
        }
      }
    }
    float* ys = y + s * n;
    for (idx p = 0; p < n; ++p) ys[p] = static_cast<float>(acc[p] + (bias ? bias[p / plane] : 0.f));
  }
}

// Max or average pooling (the average counts the padding, as AvgPool2d does).
inline void pool2d(const float* x, idx batch, const Conv& g, bool is_max, float* y) {
  const idx planes = batch * g.C, hw = g.H * g.W;
  const double inv = 1.0 / static_cast<double>(g.KH * g.KW);
  for (idx p = 0; p < planes; ++p) {
    const float* xp = x + p * hw;
    for (idx oy = 0; oy < g.HO; ++oy) {
      for (idx ox = 0; ox < g.WO; ++ox) {
        float mx = -kInf;
        double sum = 0;
        for (idx i = 0; i < g.KH; ++i) {
          const idx iy = oy * g.SH - g.PT + i;
          if (iy < 0 || iy >= g.H) continue;
          for (idx j = 0; j < g.KW; ++j) {
            const idx ix = ox * g.SW - g.PL + j;
            if (ix < 0 || ix >= g.W) continue;
            const float v = xp[iy * g.W + ix];
            if (!is_max) {
              sum += v;
            } else if (v > mx || std::isnan(v)) {
              mx = v;
            }
          }
        }
        *y++ = is_max ? mx : static_cast<float>(sum * inv);
      }
    }
  }
}

// Stacked products of two runtime values: matrix am[l] of a times matrix bm[l] of b, for each sample.
inline void batched_matmul(const float* a, const float* b, idx batch, idx M, idx K, idx N, idx stack, const int* am,
                           const int* bm, idx na, idx nb, float* y) {
  const idx n = stack * M * N;
  for (idx s = 0; s < batch; ++s) {
    for (idx l = 0; l < stack; ++l) {
      matmul(M, N, K, a + s * na + am[l] * M * K, b + s * nb + bm[l] * K * N, y + s * n + l * M * N, Epilogue{});
    }
  }
}

struct Attn {
  idx stack, heads, group, Lq, Lk, D, Dv;
  float scale;
  bool causal;
  idx nq, nk, nv;
};

// softmax(q k^T * scale [+ mask]) v over the last two axes. scratch: D * Lk + Lq * Lk floats.
inline void attention(const float* q, const float* k, const float* v, const float* mask, bool bool_mask, idx batch,
                      const Attn& a, float* y, float* scratch) {
  float* kt = scratch;
  float* sc = scratch + a.D * a.Lk;
  const idx off = a.Lk - a.Lq, n = a.stack * a.Lq * a.Dv;
  for (idx s = 0; s < batch; ++s) {
    for (idx l = 0; l < a.stack; ++l) {
      const idx h = l % a.heads;
      const idx kl = a.group == 1 ? l : (l - h) / a.heads * (a.heads / a.group) + h / a.group;
      const float* qb = q + s * a.nq + l * a.Lq * a.D;
      const float* kb = k + s * a.nk + kl * a.Lk * a.D;
      const float* vb = v + s * a.nv + kl * a.Lk * a.Dv;
      for (idx j = 0; j < a.Lk; ++j) {
        for (idx d = 0; d < a.D; ++d) kt[d * a.Lk + j] = kb[j * a.D + d];
      }
      matmul(a.Lq, a.Lk, a.D, qb, kt, sc, Epilogue{});
      for (idx i = 0; i < a.Lq; ++i) {
        float* row = sc + i * a.Lk;
        float mx = -kInf;
        for (idx j = 0; j < a.Lk; ++j) {
          float t = a.causal && j > i + off ? kNeg : row[j] * a.scale;
          if (mask) {
            const float m = mask[i * a.Lk + j];
            if (bool_mask) {
              if (m == 0.f) t = kNeg;
            } else {
              t = std::max(t + m, kNeg);
            }
          }
          row[j] = t;
          if (t > mx) mx = t;
        }
        double sum = 0;
        for (idx j = 0; j < a.Lk; ++j) {
          row[j] = std::exp(row[j] - mx);
          sum += row[j];
        }
        const float inv = static_cast<float>(1.0 / sum);
        for (idx j = 0; j < a.Lk; ++j) row[j] *= inv;
      }
      matmul(a.Lq, a.Dv, a.Lk, sc, vb, y + s * n + l * a.Lq * a.Dv, Epilogue{});
    }
  }
}

struct Norm {
  idx outer, len, inner, per;
  double eps;
  bool rms;
};

// LayerNorm / RMSNorm over `len` elements `inner` apart. gamma / beta: one per normalized element (by_len) or a
// full per-sample array. y may be x.
inline void layer_norm(const float* x, idx batch, const Norm& p, const float* gamma, bool gamma_by_len,
                       const float* beta, bool beta_by_len, float* y) {
  const idx outer = batch * p.outer, N = p.len, I = p.inner;
  for (idx o = 0; o < outer; ++o) {
    for (idx t = 0; t < I; ++t) {
      const idx b = o * N * I + t, ps = b % p.per;
      double mean = 0, v2 = 0;
      if (!p.rms) {
        for (idx k = 0; k < N; ++k) mean += x[b + k * I];
        mean /= static_cast<double>(N);
      }
      for (idx k = 0; k < N; ++k) {
        const double d = x[b + k * I] - mean;
        v2 += d * d;
      }
      const double r = 1.0 / std::sqrt(v2 / static_cast<double>(N) + p.eps);
      for (idx k = 0; k < N; ++k) {
        const idx i = b + k * I;
        double v = (x[i] - mean) * r;
        if (gamma) v *= gamma[gamma_by_len ? k : ps + k * I];
        if (beta) v += beta[beta_by_len ? k : ps + k * I];
        y[i] = static_cast<float>(v);
      }
    }
  }
}

// Softmax or log-softmax over `len` elements `inner` apart. y may be x.
inline void softmax(const float* x, idx outer, idx N, idx I, bool log, float* y) {
  for (idx o = 0; o < outer; ++o) {
    for (idx t = 0; t < I; ++t) {
      const idx b = o * N * I + t;
      float m = -kInf;
      for (idx k = 0; k < N; ++k) m = std::max(m, x[b + k * I]);
      double sum = 0;
      for (idx k = 0; k < N; ++k) sum += std::exp(static_cast<double>(x[b + k * I]) - m);
      if (log) {
        const double ls = m + std::log(sum);
        for (idx k = 0; k < N; ++k) y[b + k * I] = static_cast<float>(x[b + k * I] - ls);
      } else {
        for (idx k = 0; k < N; ++k) {
          y[b + k * I] = static_cast<float>(std::exp(static_cast<double>(x[b + k * I]) - m) / sum);
        }
      }
    }
  }
}

// Running sums over `len` elements `inner` apart. y may be x.
inline void cumsum(const float* x, idx outer, idx N, idx I, float* y) {
  for (idx o = 0; o < outer; ++o) {
    for (idx t = 0; t < I; ++t) {
      const idx b = o * N * I + t;
      double acc = 0;
      for (idx k = 0; k < N; ++k) {
        acc += x[b + k * I];
        y[b + k * I] = static_cast<float>(acc);
      }
    }
  }
}

enum class Red { Sum, Mean, Max, Min, Prod, Var, Lse, ArgMax, ArgMin, Any, All };

// One result per run of `len` elements `inner` apart.
inline void reduce(const float* x, idx outer, idx N, idx I, Red m, idx ddof, float* y) {
  for (idx o = 0, q = 0; o < outer; ++o) {
    for (idx t = 0; t < I; ++t, ++q) {
      const float* p = x + o * N * I + t;
      double r = 0;
      switch (m) {
        case Red::Sum:
        case Red::Mean:
          for (idx k = 0; k < N; ++k) r += p[k * I];
          if (m == Red::Mean) r /= static_cast<double>(N);
          break;
        case Red::Max:
        case Red::Min: {
          float best = m == Red::Max ? -kInf : kInf;
          for (idx k = 0; k < N && !std::isnan(best); ++k) {
            const float v = p[k * I];
            if (std::isnan(v) || (m == Red::Max ? v > best : v < best)) best = v;
          }
          r = best;
          break;
        }
        case Red::Prod:
          r = 1;
          for (idx k = 0; k < N; ++k) r *= p[k * I];
          break;
        case Red::Var: {
          double mean = 0;
          for (idx k = 0; k < N; ++k) mean += p[k * I];
          mean /= static_cast<double>(N);
          for (idx k = 0; k < N; ++k) r += (p[k * I] - mean) * (p[k * I] - mean);
          r /= static_cast<double>(N - ddof);
          break;
        }
        case Red::Lse: {
          float mx = -kInf;
          for (idx k = 0; k < N; ++k) {
            if (p[k * I] > mx || std::isnan(p[k * I])) mx = p[k * I];
          }
          if (!std::isfinite(mx)) mx = 0.f;
          for (idx k = 0; k < N; ++k) r += std::exp(static_cast<double>(p[k * I]) - mx);
          r = std::log(r) + mx;
          break;
        }
        case Red::ArgMax:
        case Red::ArgMin: {
          if (N == 0) break;
          float best = p[0];
          for (idx k = 1; k < N && !std::isnan(best); ++k) {
            const float v = p[k * I];
            if (std::isnan(v) || (m == Red::ArgMax ? v > best : v < best)) {
              best = v;
              r = static_cast<double>(k);
            }
          }
          break;
        }
        case Red::Any:
          for (idx k = 0; k < N && r == 0; ++k) r = p[k * I] != 0.f ? 1 : 0;
          break;
        case Red::All:
          r = 1;
          for (idx k = 0; k < N && r == 1; ++k) r = p[k * I] != 0.f ? 1 : 0;
          break;
      }
      y[q] = static_cast<float>(r);
    }
  }
}

// y[i] = x[map[i]] for each sample; a negative map entry is the fill value.
inline void gather_map(const float* x, idx batch, idx nx, idx n, const std::int32_t* map, float fill, float* y) {
  for (idx s = 0; s < batch; ++s) {
    const float* xs = x + s * nx;
    float* ys = y + s * n;
    for (idx i = 0; i < n; ++i) ys[i] = map[i] < 0 ? fill : xs[map[i]];
  }
}

// One input of a concatenation: `outer` runs of `len` floats, `stride` apart in y.
inline void copy_rows(const float* x, idx nx, idx batch, idx outer, idx len, float* y, idx ny, idx stride) {
  for (idx s = 0; s < batch; ++s) {
    for (idx o = 0; o < outer; ++o) {
      const float* from = x + s * nx + o * len;
      std::copy(from, from + len, y + s * ny + o * stride);
    }
  }
}

inline std::string number(float v) {
  if (std::isfinite(v) && v == std::floor(v) && std::abs(v) < 1e15f) return std::to_string(static_cast<long long>(v));
  return std::to_string(v);
}

// Rows of a table, by index. table[ids] counts negative indices from the end, an embedding refuses them.
inline void take(const float* ids, idx count, const float* table, idx rows, idx width, bool from_end, float* y) {
  for (idx i = 0; i < count; ++i) {
    float id = ids[i];
    if (id < 0.f && from_end) id += static_cast<float>(rows);
    if (!(id >= 0.f && id < static_cast<float>(rows)) || id != std::floor(id)) {
      throw std::out_of_range("index " + number(ids[i]) + " is not a row of a " + std::to_string(rows) +
                              "-row table");
    }
    const float* row = table + static_cast<idx>(id) * width;
    std::copy(row, row + width, y + i * width);
  }
}

inline float maximum(float a, float b) { return a > b || std::isnan(a) ? a : b; }
inline float minimum(float a, float b) { return a < b || std::isnan(a) ? a : b; }

inline float pymod(float a, float b) {  // the remainder has the sign of the divisor, as in NumPy
  float r = std::fmod(a, b);
  if (r != 0.f && (r < 0.f) != (b < 0.f)) r += b;
  return r;
}

inline float softplus(float v, float beta, float threshold) {
  const float b = beta * v;
  return b > threshold ? v : (std::max(b, 0.f) + std::log1p(std::exp(-std::abs(b)))) / beta;
}
"""


# --------------------------------------------------------------------------- #
# literals
# --------------------------------------------------------------------------- #
def _flit(v: Any) -> str:
    """An exact C++ float literal: the shortest decimal that round-trips the float32 value."""
    f = np.float32(v)
    if np.isnan(f):
        return "kNaN"
    if np.isinf(f):
        return "kInf" if f > 0 else "-kInf"
    with np.printoptions(legacy=False):  # the legacy (1.13) format drops digits
        s = str(f)
    return s + "f" if "." in s or "e" in s else s + ".f"


def _dlit(v: Any) -> str:
    """An exact C++ double literal."""
    s = repr(float(v))
    if s in ("inf", "-inf", "nan"):
        raise ChainError(f"a non-finite parameter ({s}) is not supported here")
    return s if "." in s or "e" in s else s + ".0"


def _values(arr: np.ndarray) -> str:
    """The body of an array initializer: exact literals, ten per line."""
    a = np.ascontiguousarray(arr).reshape(-1)
    if a.size == 0:  # a zero-length array is not C++; nothing reads the placeholder
        a = np.zeros(1, a.dtype)
    with np.printoptions(legacy=False):
        strs = a.astype(str).tolist()
    if a.dtype == np.float32:
        strs = [t + "f" for t in strs]
        for i in np.nonzero(~np.isfinite(a))[0].tolist():
            strs[i] = _flit(a[i])
    return ",\n".join("  " + ", ".join(strs[i:i + 10]) for i in range(0, len(strs), 10))


def _namespace(name: str) -> list:
    parts = name.split("::")
    for p in parts:
        if (not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", p) or p in _KEYWORDS or "__" in p
                or re.match(r"_[A-Z]", p)):
            raise ValueError(f"name must be a C++ namespace name (identifiers, optionally joined by '::'); "
                             f"got {name!r}")
    return parts


# --------------------------------------------------------------------------- #
# loops
# --------------------------------------------------------------------------- #
def _collapse(sizes: list, strides: list) -> tuple:
    """Merge loop axes that every array walks through as one, and drop axes of size 1.

    ``sizes[0]`` is the batch, whose size is only known at run time: it holds the factor ``k`` of the
    loop bound ``B * k``. ``strides`` holds one list per array, with that array's step for each axis.
    """
    keep = [0] + [d for d in range(1, len(sizes)) if sizes[d] != 1]
    sizes = [sizes[d] for d in keep]
    strides = [[st[d] for d in keep] for st in strides]
    out_sizes, out_strides = [sizes[-1]], [[st[-1]] for st in strides]
    for d in range(len(sizes) - 2, -1, -1):
        if all(st[d] == ost[0] * out_sizes[0] for st, ost in zip(strides, out_strides)):
            out_sizes[0] *= sizes[d]  # one axis: keeps the inner stride
        else:
            out_sizes.insert(0, sizes[d])
            for st, ost in zip(strides, out_strides):
                ost.insert(0, st[d])
    return out_sizes, out_strides


def _index(strides: list, off: int = 0) -> str:
    """``i0 * 8 + i1 - i2 + 3``: the flat index of an element, for loop variables ``i0, i1, ...``."""
    terms = [(s < 0, f"i{d}" if abs(s) == 1 else f"i{d} * {abs(s)}") for d, s in enumerate(strides) if s != 0]
    if off:
        terms.append((off < 0, str(abs(off))))
    if not terms:
        return "0"
    out = ("-" if terms[0][0] else "") + terms[0][1]
    return out + "".join(f" {'-' if neg else '+'} {t}" for neg, t in terms[1:])


# --------------------------------------------------------------------------- #
# the program
# --------------------------------------------------------------------------- #
class _Program:
    """The C++ of one lowered program: arrays at namespace scope and the body of ``Session::run``."""

    def __init__(self, low: _Lowering) -> None:
        self.low = low
        self.data = bytes(low.data)
        self.arrays: list = []
        self.layouts: dict = {}
        self.emitted: set = set()
        self.body: list = []
        self.buf: dict = {}
        self.caps: list = []
        self.fscratch = 0
        self.dscratch = 0
        self._plan()
        for i, e in enumerate(low.ops):
            getattr(self, "_op_" + e["op"])(i, e)
        if low.out_slot == 0:  # the output is the input (or a view of it)
            self._line(f"std::copy(x, x + B * {_prod(low.output_shape)}, y);")
        for s, off, n in low.consts:
            self._array("float", f"k{s}", np.frombuffer(self.data, "<f4", n, off), "constant")

    # -- memory ----------------------------------------------------------- #
    def _plan(self) -> None:
        """Assign every intermediate slot a buffer, reusing the buffers of dead values (linear scan)."""
        low = self.low
        last: dict = {}
        for i, (reads, _) in enumerate(low.meta):
            for s in reads:
                last[s] = i
        free: list = []
        holder: dict = {}
        for i, e in enumerate(low.ops):
            o = e["o"]
            if o != low.out_slot:
                ip = e.get("ip")
                if ip is not None and ip in self.buf and holder.get(self.buf[ip]) == ip:
                    b = self.buf[ip]  # in place: the input dies here
                else:
                    b = self._take(free, int(e["n"]))
                self.buf[o] = b
                holder[b] = o
            dead = {s for s in low.meta[i][0] if last.get(s) == i}
            if o != low.out_slot and o not in last:
                dead.add(o)  # nothing reads it
            for s in sorted(dead):
                b = self.buf.get(s)
                if b is not None and holder.get(b) == s:
                    del holder[b]
                    free.append(b)

    def _take(self, free: list, n: int) -> int:
        fits = [b for b in free if self.caps[b] >= n]
        if fits:
            b = min(fits, key=lambda b: self.caps[b])
        elif free:
            b = max(free, key=lambda b: self.caps[b])
            self.caps[b] = n
        else:
            self.caps.append(n)
            return len(self.caps) - 1
        free.remove(b)
        return b

    def _p(self, s: int) -> str:
        if s == 0:
            return "x"
        if s in self.low.const_slots:
            return f"k{s}"
        if s == self.low.out_slot:
            return "y"
        return f"t{self.buf[s]}"

    # -- output ----------------------------------------------------------- #
    def _line(self, text: str) -> None:
        self.body.extend("  " + t if t else "" for t in text.split("\n"))

    def _array(self, ctype: str, name: str, values: np.ndarray, note: str) -> None:
        self.arrays.append(f"// {note}\nalignas(64) inline constexpr {ctype} {name}[] = {{\n{_values(values)}\n}};\n")

    def _weights(self, wt: int, layout: str) -> str:
        """``w, scale, bias`` arguments for weight set ``wt``: ``layout`` "io" (dense) is in x out, "oi" as stored."""
        e = self.low.weights[wt]
        name = f"w{wt}" if self.layouts.setdefault(wt, layout) == layout else f"w{wt}_{layout}"
        if name not in self.emitted:
            self.emitted.add(name)
            w = np.frombuffer(self.data, "i1" if e["q"] else "<f4", e["wn"], e["w"]).reshape(e["sn"], -1)
            w = w.T if layout == "io" else w
            kind = "int8 weights" if e["q"] else "weights"
            self._array("std::int8_t" if e["q"] else "float", name, w, f"{kind}, {w.shape[0]} x {w.shape[1]}")
        if e["q"] and f"s{wt}" not in self.emitted:
            self.emitted.add(f"s{wt}")
            self._array("float", f"s{wt}", np.frombuffer(self.data, "<f4", e["sn"], e["s"]), "per-row scales")
        if e["b"] is not None and f"bias{wt}" not in self.emitted:
            self.emitted.add(f"bias{wt}")
            self._array("float", f"bias{wt}", np.frombuffer(self.data, "<f4", e["bn"], e["b"]), "bias")
        return (f"{name}, {f's{wt}' if e['q'] else 'nullptr'}, "
                f"{f'bias{wt}' if e['b'] is not None else 'nullptr'}")

    def _loops(self, sizes: list, lines: list) -> None:
        bounds = ["B" if sizes[0] == 1 else f"B * {sizes[0]}"] + [str(s) for s in sizes[1:]]
        out = [f"{'  ' * d}for (idx i{d} = 0; i{d} < {b}; ++i{d}) {{" for d, b in enumerate(bounds)]
        out += ["  " * len(bounds) + t for t in lines]
        out += [f"{'  ' * d}}}" for d in reversed(range(len(bounds)))]
        self._line("\n".join(out))

    # -- elementwise ------------------------------------------------------- #
    def _op_un(self, i: int, e: dict) -> None:
        f, p, q = e["f"], e.get("p"), e.get("q")
        if f == "leaky":
            expr = f"v > 0.f ? v : v * {_flit(p)}"
        elif f == "elu":
            expr = f"v > 0.f ? v : {_flit(p)} * std::expm1(v)"
        elif f == "softplus":
            expr = f"softplus(v, {_flit(p)}, {_flit(q)})"
        elif f == "clip":
            lo, hi = "-kInf" if p is None else _flit(p), "kInf" if q is None else _flit(q)
            expr = f"v < {lo} ? {lo} : v > {hi} ? {hi} : v"
        elif f == "pows":
            expr = f"std::pow(v, {_flit(p)})"
        elif f == "round":
            s = _dlit(10.0 ** int(p))
            expr = "std::nearbyint(v)" if int(p) == 0 else \
                f"static_cast<float>(std::nearbyint(static_cast<double>(v) * {s}) / {s})"
        elif f == "nan2num":
            expr = f"std::isnan(v) ? {_flit(p)} : v == kInf ? {_flit(q)} : v == -kInf ? {_flit(e['r'])} : v"
        else:
            expr = _UNARY[f]
        x, y = self._p(e["a"]), self._p(e["o"])
        self._line(f"// {i}: {f}\nfor (idx i = 0; i < B * {e['n']}; ++i) {{\n  const float v = {x}[i];\n"
                   f"  {y}[i] = {expr};\n}}")

    def _operands(self, e: dict, names: tuple) -> tuple:
        """Loop sizes and per-array strides of a broadcasting op: the output first, then each operand."""
        ps = list(e["sh"])
        strides = [[e["n"]] + _strides(ps)]
        for k in names:
            d = e[k]
            st = _strides(ps) if d["p"] == "f" else [0] * len(ps) if d["p"] == "c" else list(d["st"])
            strides.append([d["ns"]] + st)
        return _collapse([1] + ps, strides)

    def _op_bin(self, i: int, e: dict) -> None:
        sizes, (sy, sa, sb) = self._operands(e, ("a", "b"))
        self._line(f"// {i}: {e['f']}")
        self._loops(sizes, [f"const float a = {self._p(e['a']['s'])}[{_index(sa)}], "
                            f"b = {self._p(e['b']['s'])}[{_index(sb)}];",
                            f"{self._p(e['o'])}[{_index(sy)}] = {_BINARY[e['f']]};"])

    def _op_where(self, i: int, e: dict) -> None:
        sizes, (sy, sc, sa, sb) = self._operands(e, ("c", "a", "b"))
        self._line(f"// {i}: where")
        self._loops(sizes, [f"const float c = {self._p(e['c']['s'])}[{_index(sc)}], "
                            f"a = {self._p(e['a']['s'])}[{_index(sa)}], b = {self._p(e['b']['s'])}[{_index(sb)}];",
                            f"{self._p(e['o'])}[{_index(sy)}] = c != 0.f ? a : b;"])

    # -- data movement ----------------------------------------------------- #
    def _op_gather(self, i: int, e: dict) -> None:
        x, y, n, nx = self._p(e["a"]), self._p(e["o"]), e["n"], e["nx"]
        if e["mk"] == "v":  # a strided view
            sizes, (sy, sx) = _collapse([1] + list(e["sh"]), [[n] + _strides(e["sh"]), [nx] + list(e["st"])])
            self._line(f"// {i}: strided copy")
            self._loops(sizes, [f"{y}[{_index(sy)}] = {x}[{_index(sx, e['off'])}];"])
        elif e["mk"] == "p":  # a scatter into a filled output (padding)
            sizes, (sx, sy) = _collapse([1] + list(e["ish"]), [[nx] + _strides(e["ish"]), [n] + list(e["st"])])
            self._line(f"// {i}: scatter into a filled output\nstd::fill({y}, {y} + B * {n}, {_flit(e['fill'])});")
            self._loops(sizes, [f"{y}[{_index(sy, e['off'])}] = {x}[{_index(sx)}];"])
        else:  # an explicit index map
            self._array("std::int32_t", f"map{i}", np.frombuffer(self.data, "<i4", n, e["mo"]), f"index map {i}")
            self._line(f"// {i}: index map\ngather_map({x}, B, {nx}, {n}, map{i}, {_flit(e['fill'])}, {y});")

    def _op_concat(self, i: int, e: dict) -> None:
        self._line(f"// {i}: concatenate")
        at = 0
        for s, ns, ln in e["parts"]:
            dst = self._p(e["o"]) + (f" + {at}" if at else "")
            self._line(f"copy_rows({self._p(s)}, {ns}, B, {e['outer']}, {ln}, {dst}, {e['n']}, {e['tot']});")
            at += ln

    def _op_take(self, i: int, e: dict) -> None:
        self._line(f"// {i}: embedding\ntake({self._p(e['a'])}, B * {e['nid']}, {self._p(e['t'])}, {e['R']}, {e['E']}, "
                   f"{'true' if e.get('neg') else 'false'}, {self._p(e['o'])});")

    # -- dense layers, convolutions, attention ---------------------------- #
    def _op_gemm(self, i: int, e: dict) -> None:
        self._line(f"// {i}: dense {e['I']} -> {e['O']}\ndense({self._p(e['a'])}, B * {e['rows']}, {e['I']}, {e['O']}, "
                   f"{self._weights(e['wt'], 'io')}, {self._p(e['o'])});")

    @staticmethod
    def _geometry(e: dict) -> str:
        vals = [e["C"], e["H"], e["Wd"], e.get("O", e["C"]), e.get("G", 1), e["KH"], e["KW"], e["SH"], e["SW"],
                e["PT"], e["PL"], e.get("DH", 1), e.get("DW", 1), e["HO"], e["WO"]]
        return "Conv{" + ", ".join(str(int(v)) for v in vals) + "}"

    def _op_conv(self, i: int, e: dict) -> None:
        direct = (e["KH"] == e["KW"] == e["SH"] == e["SW"] == 1 and e["PT"] == e["PL"] == 0
                  and e["HO"] == e["H"] and e["WO"] == e["Wd"])
        if not direct:
            self.fscratch = max(self.fscratch, e["C"] // e["G"] * e["KH"] * e["KW"] * e["HO"] * e["WO"])
        self._line(f"// {i}: conv {e['KH']}x{e['KW']}, {e['C']} -> {e['O']} channels\n"
                   f"conv2d({self._p(e['a'])}, B, {self._geometry(e)}, {self._weights(e['wt'], 'oi')}, "
                   f"{self._p(e['o'])}, {'nullptr' if direct else 'fs'});")

    def _op_convt(self, i: int, e: dict) -> None:
        self.dscratch = max(self.dscratch, e["n"])
        self._line(f"// {i}: transposed conv {e['KH']}x{e['KW']}, {e['C']} -> {e['O']} channels\n"
                   f"conv_transpose2d({self._p(e['a'])}, B, {self._geometry(e)}, {self._weights(e['wt'], 'oi')}, "
                   f"{self._p(e['o'])}, ds);")

    def _op_maxpool(self, i: int, e: dict) -> None:
        self._line(f"// {i}: max pool {e['KH']}x{e['KW']}\n"
                   f"pool2d({self._p(e['a'])}, B, {self._geometry(e)}, true, {self._p(e['o'])});")

    def _op_avgpool(self, i: int, e: dict) -> None:
        self._line(f"// {i}: average pool {e['KH']}x{e['KW']}\n"
                   f"pool2d({self._p(e['a'])}, B, {self._geometry(e)}, false, {self._p(e['o'])});")

    def _op_bmm(self, i: int, e: dict) -> None:
        am = _positions(e["sh"], e["sa"], 0).tolist()
        bm = _positions(e["sh"], e["sb"], 0).tolist()
        self._line(f"// {i}: matmul of two values\n{{\n  static constexpr int am[] = {{{', '.join(map(str, am))}}};\n"
                   f"  static constexpr int bm[] = {{{', '.join(map(str, bm))}}};\n"
                   f"  batched_matmul({self._p(e['a'])}, {self._p(e['b'])}, B, {e['M']}, {e['K']}, {e['N']}, "
                   f"{e['nl']}, am, bm, {e['na']}, {e['nb']}, {self._p(e['o'])});\n}}")

    def _op_attn(self, i: int, e: dict) -> None:
        self.fscratch = max(self.fscratch, e["D"] * e["Lk"] + e["Lq"] * e["Lk"])
        geo = (f"Attn{{{e['nl']}, {e['Hq']}, {e['G']}, {e['Lq']}, {e['Lk']}, {e['D']}, {e['Dv']}, {_flit(e['scale'])}, "
               f"{'true' if e['causal'] else 'false'}, {e['nq']}, {e['nk']}, {e['nv']}}}")
        mask = self._p(e["m"]) if e["m"] >= 0 else "nullptr"
        self._line(f"// {i}: attention\nattention({self._p(e['q'])}, {self._p(e['k'])}, {self._p(e['v'])}, {mask}, "
                   f"{'true' if e['mb'] else 'false'}, B, {geo}, {self._p(e['o'])}, fs);")

    # -- reductions, softmax, normalization -------------------------------- #
    def _op_norm(self, i: int, e: dict) -> None:
        g = self._p(e["g"]) if e["g"] >= 0 else "nullptr"
        b = self._p(e["b"]) if e["b"] >= 0 else "nullptr"
        self._line(f"// {i}: {'RMS' if e['rms'] else 'layer'} norm\n"
                   f"layer_norm({self._p(e['a'])}, B, Norm{{{e['outer']}, {e['len']}, {e['inner']}, {e['n']}, "
                   f"{_dlit(e['eps'])}, {'true' if e['rms'] else 'false'}}}, {g}, {'true' if e['gv'] else 'false'}, "
                   f"{b}, {'true' if e['bv'] else 'false'}, {self._p(e['o'])});")

    def _op_softmax(self, i: int, e: dict) -> None:
        self._line(f"// {i}: {'log-' if e['log'] else ''}softmax\nsoftmax({self._p(e['a'])}, B * {e['outer']}, "
                   f"{e['len']}, {e['inner']}, {'true' if e['log'] else 'false'}, {self._p(e['o'])});")

    def _op_cumsum(self, i: int, e: dict) -> None:
        self._line(f"// {i}: cumsum\ncumsum({self._p(e['a'])}, B * {e['outer']}, {e['len']}, {e['inner']}, "
                   f"{self._p(e['o'])});")

    def _op_reduce(self, i: int, e: dict) -> None:
        self._line(f"// {i}: {e['m']}\nreduce({self._p(e['a'])}, B * {e['outer']}, {e['len']}, {e['inner']}, "
                   f"Red::{_REDUCE[e['m']]}, {e['dd']}, {self._p(e['o'])});")


def _header(low: _Lowering, prog: _Program, parts: list, quantize: Optional[str], file: str) -> str:
    name = "::".join(parts)
    guard = "AXYVORA_" + "_".join(p.upper() for p in parts) + "_HPP_"
    nin, nout = _prod(low.input_shape), _prod(low.output_shape)
    nbytes = sum(e["wn"] * (1 if e["q"] else 4) + 4 * (e["sn"] if e["q"] else 0) + 4 * e["bn"] for e in low.weights)

    def shape(s: tuple) -> str:
        return f"std::array<std::size_t, {len(s)}>{{{{{', '.join(map(str, s))}}}}}" if s else \
            "std::array<std::size_t, 0>{}"

    nbuf = len(prog.caps)
    grow = "".join(f"    buf_[{b}].resize(batch * {c});\n" for b, c in enumerate(prog.caps))
    ptrs = "".join(f"  float* const t{b} = buf_[{b}].data();\n" for b in range(nbuf))
    if prog.fscratch:
        ptrs += "  float* const fs = fs_.data();\n"
    if prog.dscratch:
        ptrs += "  double* const ds = ds_.data();\n"
    members = (f"  std::size_t batch_ = 0;\n  std::array<std::vector<float>, {nbuf}> buf_;\n"
               + (f"  std::vector<float> fs_ = std::vector<float>({prog.fscratch});\n" if prog.fscratch else "")
               + (f"  std::vector<double> ds_ = std::vector<double>({prog.dscratch});\n" if prog.dscratch else ""))
    reserve = (f"  if (batch > batch_) {{\n{grow}    batch_ = batch;\n  }}\n" if nbuf else "")
    layers = low.describe()
    return f"""\
// {name}: generated by Axyvora ML {__version__}. {layers}; input {list(low.input_shape)} -> output \
{list(low.output_shape)} per sample{', int8 weights' if quantize else ''}, {nbytes:,} bytes of weights.
// C++17, one header, nothing but the standard library. Build with optimization (-O2) and without -ffast-math.
//
//   #include "{file}"
//   std::vector<float> y = {name}::predict(x);  // x: batch * INPUT_SIZE floats, row-major; thread-safe
//   {name}::Session session;                    // keeps its buffers between calls: one per thread
//   session.run(x.data(), batch, y.data());
#ifndef {guard}
#define {guard}

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {name} {{

inline constexpr auto INPUT_SHAPE = {shape(low.input_shape)};  // per sample
inline constexpr std::size_t INPUT_SIZE = {nin};
inline constexpr auto OUTPUT_SHAPE = {shape(low.output_shape)};
inline constexpr std::size_t OUTPUT_SIZE = {nout};
inline constexpr bool QUANTIZED = {'true' if quantize else 'false'};

namespace detail {{
{_RUNTIME}
{''.join(prog.arrays)}}}  // namespace detail

// Runs the model and keeps its buffers between calls: no allocation once a batch that large has run.
// Not thread-safe: use one Session per thread.
class Session {{
 public:
  // x: batch * INPUT_SIZE floats, row-major; y: batch * OUTPUT_SIZE floats. x and y must not overlap.
  void run(const float* x, std::size_t batch, float* y);
  // The same with the size checked: x.size() must be a multiple of INPUT_SIZE.
  std::vector<float> run(const std::vector<float>& x);

 private:
{members}}};

inline void Session::run(const float* x, std::size_t batch, float* y) {{
  using namespace detail;
  const idx B = static_cast<idx>(batch);
{reserve}{ptrs}
{chr(10).join(prog.body)}
}}

inline std::vector<float> Session::run(const std::vector<float>& x) {{
  if (x.size() % INPUT_SIZE != 0) {{
    throw std::invalid_argument("{name}: expected a multiple of {nin} inputs (batch * INPUT_SIZE), got " +
                                std::to_string(x.size()));
  }}
  std::vector<float> y(x.size() / INPUT_SIZE * OUTPUT_SIZE);
  run(x.data(), x.size() / INPUT_SIZE, y.data());
  return y;
}}

// batch * INPUT_SIZE floats (row-major) in, batch * OUTPUT_SIZE floats out. Thread-safe.
inline std::vector<float> predict(const float* x, std::size_t batch) {{
  std::vector<float> y(batch * OUTPUT_SIZE);
  Session().run(x, batch, y.data());
  return y;
}}

// The same with the size checked: x.size() must be a multiple of INPUT_SIZE.
inline std::vector<float> predict(const std::vector<float>& x) {{ return Session().run(x); }}

}}  // namespace {name}

#endif  // {guard}
"""


def to_cpp(model: Any, example_inputs: Any = None, path: Optional[str] = None, *, quantize: Optional[str] = None,
           name: str = "model") -> str:
    """A C++17 header that runs ``model`` with no dependencies; also written to ``path`` if given.

    ``model`` is an ``.axm`` path or bytes, an ``ExportedProgram``, or a model plus
    ``example_inputs`` (one batch; it is exported with a dynamic batch). The coverage is
    :func:`~axyvora._javascript.to_javascript`'s: MLPs, CNNs (1-D and 2-D convolutions, transposed
    convolutions, pooling, BatchNorm), residual and other branching graphs, LayerNorm / RMSNorm /
    GroupNorm, attention and Transformer encoders, embeddings, recurrent layers, and the elementwise
    math, reductions and reshapes between them. Anything else, and any op that would mix the samples
    of a batch, raises ``ChainError`` with the reason.

    ``name`` is the C++ namespace (``"vision::classifier"`` nests). The header defines
    ``predict(x)`` (a ``std::vector<float>`` of ``batch * INPUT_SIZE`` values, or a pointer and a
    batch size; thread-safe), ``Session`` (keeps its buffers between calls; one per thread),
    ``INPUT_SHAPE``, ``INPUT_SIZE``, ``OUTPUT_SHAPE``, ``OUTPUT_SIZE`` and ``QUANTIZED``.
    ``quantize="int8"`` stores dense and convolution weights as int8 with per-output-row scales
    (about 4x less weight data). Errors are exceptions: ``std::invalid_argument`` for an input
    size that is not a multiple of ``INPUT_SIZE``, ``std::out_of_range`` for an embedding index
    outside the table.
    """
    if quantize not in (None, "int8"):
        raise ValueError(f"quantize must be None or 'int8', got {quantize!r}")
    parts = _namespace(name)
    low = _Lowering(_load(model, example_inputs), quantize, target="C++")
    if _prod(low.input_shape) == 0:
        raise ChainError(f"the input has no elements per sample (shape {list(low.input_shape)})")
    file = os.path.basename(path) if path is not None else f"{parts[-1]}.hpp"
    source = _header(low, _Program(low), parts, quantize, file)
    if path is not None:
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:  # the same bytes on every OS
            f.write(source)
        os.replace(tmp, path)
    return source
