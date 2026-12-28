"""Functional neural-network operations (``axyvora.nn.functional``, usually ``F``)."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Union

import numpy as np

from .. import ops as _ops
from .._state import no_grad
from .._tensor import Tensor
from ..ops import elementwise as _E
from ..ops import linalg as _L
from ..ops import nn as _N
from ..ops._helpers import to_tensor, wide

IntOrPair = Union[int, Sequence[int]]

__all__ = [
    # activations
    "relu", "relu6", "leaky_relu", "elu", "selu", "celu", "gelu", "silu", "swish", "mish", "softplus",
    "softsign", "sigmoid", "tanh", "hardtanh", "hardsigmoid", "hardswish", "logsigmoid", "softmax",
    "log_softmax", "softmin", "glu", "prelu", "threshold",
    # layers
    "linear", "bilinear", "dropout", "dropout2d", "embedding", "one_hot", "pad", "interpolate", "upsample",
    "conv1d", "conv2d", "conv_transpose1d", "conv_transpose2d", "max_pool1d", "max_pool2d", "avg_pool1d",
    "avg_pool2d", "adaptive_avg_pool1d", "adaptive_avg_pool2d", "global_avg_pool2d", "pixel_shuffle",
    # normalisation
    "batch_norm", "layer_norm", "group_norm", "instance_norm", "rms_norm", "normalize",
    # attention / similarity
    "scaled_dot_product_attention", "cosine_similarity", "pairwise_distance",
    # losses
    "mse_loss", "l1_loss", "smooth_l1_loss", "huber_loss", "cross_entropy", "nll_loss",
    "binary_cross_entropy", "binary_cross_entropy_with_logits", "kl_div", "cosine_embedding_loss",
    "margin_ranking_loss", "triplet_margin_loss", "sigmoid_focal_loss", "gaussian_nll_loss",
    "poisson_nll_loss", "hinge_embedding_loss",
]


def _pair(v: IntOrPair) -> tuple[int, int]:
    if isinstance(v, (int, np.integer)):
        return int(v), int(v)
    t = tuple(int(i) for i in v)
    if len(t) == 1:
        return t[0], t[0]
    return t[0], t[1]


# --------------------------------------------------------------------------- #
# activations
# --------------------------------------------------------------------------- #
def relu(x: Tensor) -> Tensor:
    return _ops.relu(x)


def relu6(x: Tensor) -> Tensor:
    return hardtanh(x, 0.0, 6.0)


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    return _E.LeakyRelu.apply(to_tensor(x), negative_slope=float(negative_slope))


def elu(x: Tensor, alpha: float = 1.0) -> Tensor:
    return _E.Elu.apply(to_tensor(x), alpha=float(alpha))


_SELU_ALPHA = 1.6732632423543772
_SELU_SCALE = 1.0507009873554805


def selu(x: Tensor) -> Tensor:
    return elu(x, _SELU_ALPHA) * _SELU_SCALE


def celu(x: Tensor, alpha: float = 1.0) -> Tensor:
    return elu(x / alpha, 1.0) * alpha


def gelu(x: Tensor, approximate: str = "none") -> Tensor:
    if approximate not in ("none", "tanh"):
        raise ValueError("approximate must be 'none' or 'tanh'")
    return _E.Gelu.apply(to_tensor(x), approximate=approximate)


def silu(x: Tensor) -> Tensor:
    return _E.Silu.apply(to_tensor(x))


swish = silu


def softplus(x: Tensor, beta: float = 1.0, threshold: float = 20.0) -> Tensor:
    return _E.Softplus.apply(to_tensor(x), beta=float(beta), threshold=float(threshold))


def mish(x: Tensor) -> Tensor:
    return x * _ops.tanh(softplus(x))


def softsign(x: Tensor) -> Tensor:
    return x / (_ops.abs(x) + 1.0)


def sigmoid(x: Tensor) -> Tensor:
    return _ops.sigmoid(x)


def tanh(x: Tensor) -> Tensor:
    return _ops.tanh(x)


def hardtanh(x: Tensor, min_val: float = -1.0, max_val: float = 1.0) -> Tensor:
    return _ops.clip(x, min_val, max_val)


def hardsigmoid(x: Tensor) -> Tensor:
    return _ops.clip(x / 6.0 + 0.5, 0.0, 1.0)


def hardswish(x: Tensor) -> Tensor:
    return x * hardsigmoid(x)


def logsigmoid(x: Tensor) -> Tensor:
    return _E.LogSigmoid.apply(to_tensor(x))


def softmax(x: Tensor, dim: int = -1, axis: Optional[int] = None) -> Tensor:
    return _ops.softmax(x, dim if axis is None else axis)


def log_softmax(x: Tensor, dim: int = -1, axis: Optional[int] = None) -> Tensor:
    return _ops.log_softmax(x, dim if axis is None else axis)


def softmin(x: Tensor, dim: int = -1) -> Tensor:
    return _ops.softmax(-x, dim)


def glu(x: Tensor, dim: int = -1) -> Tensor:
    a, b = _ops.chunk(x, 2, dim)
    return a * _ops.sigmoid(b)


def prelu(x: Tensor, weight: Tensor) -> Tensor:
    w = weight
    if x.ndim > 1 and weight.numel() > 1:
        w = weight.reshape((1, -1) + (1,) * (x.ndim - 2))
    return _ops.where(x > 0, x, x * w)


def threshold(x: Tensor, threshold: float, value: float) -> Tensor:
    return _ops.where(x > threshold, x, value)


# --------------------------------------------------------------------------- #
# basic layers
# --------------------------------------------------------------------------- #
def linear(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    return _ops.linear(x, weight, bias)


def bilinear(x1: Tensor, x2: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    out = _ops.einsum("...i,oij,...j->...o", x1, weight, x2)
    return out if bias is None else out + bias


def dropout(x: Tensor, p: float = 0.5, training: bool = True, key: Any = None) -> Tensor:
    """Inverted dropout: zero entries with probability ``p`` and rescale by ``1/(1-p)``."""
    if not training or p == 0.0:
        return x
    if not 0.0 <= p < 1.0:
        if p == 1.0:
            return x * 0.0
        raise ValueError(f"dropout probability has to be in [0, 1), got {p}")
    if x.dtype.kind not in "fc":  # integer or bool input: the 0/1 mask, as before
        return x * _ops.bernoulli_like(x, 1.0 - p, key=key) * (1.0 / (1.0 - p))
    return x * _ops._dropout_mask(x, p, key=key)  # the mask already holds the 1/(1-p) scale


def dropout2d(x: Tensor, p: float = 0.5, training: bool = True, key: Any = None) -> Tensor:
    """Drop whole channels of an ``(N, C, H, W)`` tensor."""
    if not training or p == 0.0:
        return x
    probe = x[:, :, :1, :1]
    if x.dtype.kind not in "fc":
        return x * _ops.bernoulli_like(probe, 1.0 - p, key=key) * (1.0 / (1.0 - p))
    return x * _ops._dropout_mask(probe, p, key=key)


def embedding(ids: Any, weight: Tensor, padding_idx: Optional[int] = None) -> Tensor:
    """Rows of ``weight`` by id. Ids outside of ``[0, len(weight))`` raise ``IndexError``; the row ``padding_idx``
    (counted from the end if negative) is looked up like any other but gets no gradient."""
    ids = to_tensor(ids)
    if ids.dtype.kind not in "iu":
        raise TypeError(f"embedding indices must be integers, got {ids.dtype}")
    out = _ops._lookup(weight, ids)
    if padding_idx is not None and out.requires_grad:
        padding_idx = padding_idx + weight.shape[0] if padding_idx < 0 else padding_idx
        out = _ops.where((ids != padding_idx).unsqueeze(-1), out, out.detach())
    return out


def one_hot(x: Any, num_classes: int = -1, dtype: Any = None) -> Tensor:
    x = to_tensor(x)
    if num_classes < 0:
        num_classes = int(x.numpy().max()) + 1
    return _ops.one_hot(x, num_classes, dtype=np.int64 if dtype is None else dtype)


def pad(x: Tensor, pad: Sequence[int], mode: str = "constant", value: float = 0.0) -> Tensor:
    """PyTorch-style padding: ``pad=(left, right, top, bottom, ...)`` from the last dim."""
    x = to_tensor(x)
    if len(pad) % 2:
        raise ValueError("padding length must be even")
    pairs = [(0, 0)] * x.ndim
    for i in range(len(pad) // 2):
        pairs[x.ndim - 1 - i] = (int(pad[2 * i]), int(pad[2 * i + 1]))
    if mode == "constant":
        return _ops.pad(x, pairs, value)
    if mode not in ("reflect", "replicate", "circular"):
        raise ValueError(f"unsupported padding mode {mode!r}")
    out = x
    for axis, (before, after) in enumerate(pairs):
        if before == 0 and after == 0:
            continue
        n = out.shape[axis]
        pre = (slice(None),) * axis
        if mode == "reflect":
            left = out[pre + (slice(before, 0, -1),)]
            right = out[pre + (slice(n - 2, n - 2 - after, -1),)]
        elif mode == "replicate":
            left = _ops.repeat(out[pre + (slice(0, 1),)], before, axis) if before else None
            right = _ops.repeat(out[pre + (slice(n - 1, n),)], after, axis) if after else None
        else:
            left = out[pre + (slice(n - before, n),)]
            right = out[pre + (slice(0, after),)]
        parts = [p for p in (left if before else None, out, right if after else None) if p is not None]
        out = _ops.concatenate(parts, axis)
    return out


def interpolate(x: Tensor, size: Optional[IntOrPair] = None, scale_factor: Optional[Any] = None,
                mode: str = "nearest", align_corners: bool = False) -> Tensor:
    """Resize ``(N, C, H, W)`` (or ``(N, C, L)``) tensors with nearest / bilinear sampling."""
    x = to_tensor(x)
    spatial = x.shape[2:]
    nd = len(spatial)
    if size is not None:
        out_size = (size,) * nd if isinstance(size, int) else tuple(size)
    elif scale_factor is not None:
        sf = (scale_factor,) * nd if not isinstance(scale_factor, (tuple, list)) else tuple(scale_factor)
        out_size = tuple(int(math.floor(s * f)) for s, f in zip(spatial, sf))
    else:
        raise ValueError("either size or scale_factor must be given")
    out = x
    for d in range(nd):
        axis = 2 + d
        n_in, n_out = spatial[d], out_size[d]
        if n_in == n_out:
            continue
        if mode == "nearest":
            if n_out % n_in == 0:
                out = _ops.repeat(out, n_out // n_in, axis)
            else:
                idx = np.minimum(np.floor(np.arange(n_out) * (n_in / n_out)).astype(np.int64), n_in - 1)
                out = _ops.index_select(out, axis, _ops.tensor(idx))
        elif mode in ("bilinear", "linear"):
            if align_corners and n_out > 1:
                src = np.arange(n_out) * (n_in - 1) / (n_out - 1)
            else:
                src = np.clip((np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5, 0, n_in - 1)
            i0 = np.floor(src).astype(np.int64)
            i1 = np.minimum(i0 + 1, n_in - 1)
            w1 = (src - i0).astype(x.dtype)
            shape = [1] * out.ndim
            shape[axis] = n_out
            w1t = _ops.tensor(w1.reshape(shape))
            a = _ops.index_select(out, axis, _ops.tensor(i0))
            b = _ops.index_select(out, axis, _ops.tensor(i1))
            out = a * (1.0 - w1t) + b * w1t
        else:
            raise ValueError(f"unsupported interpolation mode {mode!r}")
    return out


upsample = interpolate


# --------------------------------------------------------------------------- #
# convolution & pooling
# --------------------------------------------------------------------------- #
def _conv_padding(padding: Any, kernel: tuple[int, int], dilation: tuple[int, int],
                  stride: tuple[int, int]) -> tuple[int, int, int, int]:
    if isinstance(padding, str):
        if padding == "valid":
            return 0, 0, 0, 0
        if padding == "same":
            if stride != (1, 1):
                raise ValueError("padding='same' requires stride 1")
            th = dilation[0] * (kernel[0] - 1)
            tw = dilation[1] * (kernel[1] - 1)
            return th // 2, th - th // 2, tw // 2, tw - tw // 2
        raise ValueError(f"unknown padding {padding!r}")
    if isinstance(padding, (int, np.integer)):
        p = int(padding)
        return p, p, p, p
    padding = tuple(int(p) for p in padding)
    if len(padding) == 2:
        return padding[0], padding[0], padding[1], padding[1]
    if len(padding) == 4:
        return padding  # type: ignore[return-value]
    raise ValueError(f"invalid padding {padding!r}")


def conv2d(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None, stride: IntOrPair = 1,
           padding: Any = 0, dilation: IntOrPair = 1, groups: int = 1) -> Tensor:
    """2-D convolution. ``x``: ``(N, C, H, W)``, ``weight``: ``(O, C/groups, KH, KW)``."""
    x = to_tensor(x)
    if x.ndim == 3:
        return conv2d(x.unsqueeze(0), weight, bias, stride, padding, dilation, groups).squeeze(0)
    st, dl = _pair(stride), _pair(dilation)
    pd = _conv_padding(padding, tuple(weight.shape[2:]), dl, st)
    if x.shape[1] != weight.shape[1] * groups:
        raise ValueError(f"conv2d: input has {x.shape[1]} channels, weight expects {weight.shape[1] * groups}")
    out = _N.Conv2d.apply(x, weight, stride=st, padding=pd, dilation=dl, groups=int(groups))
    if bias is not None:
        out = out + bias.reshape((1, -1, 1, 1))
    return out


def conv1d(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None, stride: int = 1,
           padding: Any = 0, dilation: int = 1, groups: int = 1) -> Tensor:
    """1-D convolution. ``x``: ``(N, C, L)``, ``weight``: ``(O, C/groups, K)``."""
    x = to_tensor(x)
    if isinstance(padding, str):
        pad2: Any = padding
    else:
        p = padding if isinstance(padding, (int, np.integer)) else tuple(padding)
        pad2 = (0, 0, p, p) if isinstance(p, (int, np.integer)) else (0, 0, p[0], p[-1])
    out = conv2d(x.unsqueeze(2), weight.unsqueeze(2), None, (1, stride), pad2, (1, dilation), groups)
    out = out.squeeze(2)
    if bias is not None:
        out = out + bias.reshape((1, -1, 1))
    return out


def conv_transpose2d(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None, stride: IntOrPair = 1,
                     padding: IntOrPair = 0, output_padding: IntOrPair = 0, groups: int = 1,
                     dilation: IntOrPair = 1) -> Tensor:
    """Transposed 2-D convolution; ``weight``: ``(C_in, C_out/groups, KH, KW)``."""
    x = to_tensor(x)
    st, dl, op = _pair(stride), _pair(dilation), _pair(output_padding)
    ph, pw = _pair(padding)
    out = _N.ConvTranspose2d.apply(x, weight, stride=st, padding=(ph, ph, pw, pw), dilation=dl,
                                   groups=int(groups), output_padding=op)
    if bias is not None:
        out = out + bias.reshape((1, -1, 1, 1))
    return out


def conv_transpose1d(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None, stride: int = 1,
                     padding: int = 0, output_padding: int = 0, groups: int = 1, dilation: int = 1) -> Tensor:
    out = conv_transpose2d(x.unsqueeze(2), weight.unsqueeze(2), None, (1, stride), (0, padding),
                           (0, output_padding), groups, (1, dilation)).squeeze(2)
    if bias is not None:
        out = out + bias.reshape((1, -1, 1))
    return out


def _pool_args(kernel_size: IntOrPair, stride: Optional[IntOrPair], padding: IntOrPair):
    k = _pair(kernel_size)
    s = k if stride is None else _pair(stride)
    p = _pair(padding)
    return k, s, (p[0], p[0], p[1], p[1])


def max_pool2d(x: Tensor, kernel_size: IntOrPair, stride: Optional[IntOrPair] = None,
               padding: IntOrPair = 0) -> Tensor:
    k, s, p = _pool_args(kernel_size, stride, padding)
    return _N.MaxPool2d.apply(to_tensor(x), kernel_size=k, stride=s, padding=p)


def avg_pool2d(x: Tensor, kernel_size: IntOrPair, stride: Optional[IntOrPair] = None,
               padding: IntOrPair = 0) -> Tensor:
    k, s, p = _pool_args(kernel_size, stride, padding)
    return _N.AvgPool2d.apply(to_tensor(x), kernel_size=k, stride=s, padding=p)


def max_pool1d(x: Tensor, kernel_size: int, stride: Optional[int] = None, padding: int = 0) -> Tensor:
    s = kernel_size if stride is None else stride
    return max_pool2d(x.unsqueeze(2), (1, kernel_size), (1, s), (0, padding)).squeeze(2)


def avg_pool1d(x: Tensor, kernel_size: int, stride: Optional[int] = None, padding: int = 0) -> Tensor:
    s = kernel_size if stride is None else stride
    return avg_pool2d(x.unsqueeze(2), (1, kernel_size), (1, s), (0, padding)).squeeze(2)


def _adaptive_axis(x: Tensor, axis: int, out_size: int) -> Tensor:
    n = x.shape[axis]
    if out_size == n:
        return x
    pre = (slice(None),) * axis
    if n % out_size == 0:
        k = n // out_size
        shape = x.shape[:axis] + (out_size, k) + x.shape[axis + 1:]
        return x.reshape(shape).mean(axis=axis + 1)
    parts = []
    for i in range(out_size):
        lo = (i * n) // out_size
        hi = -((-(i + 1) * n) // out_size)
        parts.append(x[pre + (slice(lo, hi),)].mean(axis=axis, keepdims=True))
    return _ops.concatenate(parts, axis)


def adaptive_avg_pool2d(x: Tensor, output_size: IntOrPair) -> Tensor:
    x = to_tensor(x)
    oh, ow = (output_size, output_size) if isinstance(output_size, int) else tuple(output_size)
    oh = x.shape[-2] if oh is None else oh
    ow = x.shape[-1] if ow is None else ow
    if oh == 1 and ow == 1:
        return x.mean(axis=(-2, -1), keepdims=True)
    return _adaptive_axis(_adaptive_axis(x, x.ndim - 2, oh), x.ndim - 1, ow)


def adaptive_avg_pool1d(x: Tensor, output_size: int) -> Tensor:
    x = to_tensor(x)
    if output_size == 1:
        return x.mean(axis=-1, keepdims=True)
    return _adaptive_axis(x, x.ndim - 1, output_size)


def global_avg_pool2d(x: Tensor) -> Tensor:
    """``(N, C, H, W) -> (N, C)``."""
    return to_tensor(x).mean(axis=(2, 3))


def pixel_shuffle(x: Tensor, upscale_factor: int) -> Tensor:
    n, c, h, w = x.shape
    r = upscale_factor
    out = x.reshape(n, c // (r * r), r, r, h, w).permute(0, 1, 4, 2, 5, 3)
    return out.reshape(n, c // (r * r), h * r, w * r)


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #
def _as_inputs(out: Tensor, *inputs: Optional[Tensor]) -> Tensor:
    """``out``, computed from a :func:`wide` input, in the common dtype of the op's ``inputs``."""
    dtype = np.result_type(*[t.dtype for t in inputs if t is not None])
    return out if out.dtype == dtype or dtype.kind != "f" else out.astype(dtype)


def _affine(out: Tensor, weight: Optional[Tensor], bias: Optional[Tensor], shape: Any = None) -> Tensor:
    if weight is not None:
        out = out * (weight if shape is None else weight.reshape(shape))
    if bias is not None:
        out = out + (bias if shape is None else bias.reshape(shape))
    return out


def batch_norm(x: Tensor, running_mean: Optional[Tensor], running_var: Optional[Tensor],
               weight: Optional[Tensor] = None, bias: Optional[Tensor] = None, training: bool = False,
               momentum: float = 0.1, eps: float = 1e-5) -> Tensor:
    """Batch normalisation over all axes except the channel axis (1)."""
    x = to_tensor(x)
    axes = (0,) + tuple(range(2, x.ndim))
    shape = (1, -1) + (1,) * (x.ndim - 2)
    h = wide(x)
    if training:
        mean = h.mean(axis=axes, keepdims=True)
        var = h.var(axis=axes, keepdims=True)
        if running_mean is not None and running_var is not None:
            n = x.numel() // x.shape[1]
            with no_grad():
                bm = mean.detach().reshape(-1)
                bv = var.detach().reshape(-1) * (n / max(n - 1, 1))
                running_mean.mul_(1.0 - momentum).add_(bm.astype(running_mean.dtype), alpha=momentum)
                running_var.mul_(1.0 - momentum).add_(bv.astype(running_var.dtype), alpha=momentum)
        stats: tuple = ()
    else:
        if running_mean is None or running_var is None:
            raise ValueError("running statistics are required when training=False")
        mean = running_mean.reshape(shape)
        var = running_var.reshape(shape)
        stats = (running_mean, running_var)
    out = _affine((h - mean) * _ops.rsqrt(var + eps), weight, bias, shape)
    return _as_inputs(out, x, weight, bias, *stats)


def layer_norm(x: Tensor, normalized_shape: Union[int, Sequence[int]], weight: Optional[Tensor] = None,
               bias: Optional[Tensor] = None, eps: float = 1e-5) -> Tensor:
    x = to_tensor(x)
    k = 1 if isinstance(normalized_shape, int) else len(tuple(normalized_shape))
    axes = tuple(range(x.ndim - k, x.ndim))
    h = wide(x)
    mean = h.mean(axis=axes, keepdims=True)
    var = h.var(axis=axes, keepdims=True)
    return _as_inputs(_affine((h - mean) * _ops.rsqrt(var + eps), weight, bias), x, weight, bias)


def rms_norm(x: Tensor, normalized_shape: Union[int, Sequence[int]], weight: Optional[Tensor] = None,
             eps: float = 1e-6) -> Tensor:
    x = to_tensor(x)
    k = 1 if isinstance(normalized_shape, int) else len(tuple(normalized_shape))
    axes = tuple(range(x.ndim - k, x.ndim))
    h = wide(x)
    out = _affine(h * _ops.rsqrt((h * h).mean(axis=axes, keepdims=True) + eps), weight, None)
    return _as_inputs(out, x, weight)


def group_norm(x: Tensor, num_groups: int, weight: Optional[Tensor] = None, bias: Optional[Tensor] = None,
               eps: float = 1e-5) -> Tensor:
    x = to_tensor(x)
    n, c = x.shape[:2]
    if num_groups < 1 or c % num_groups:
        raise ValueError(f"group_norm: {c} channels cannot be divided into {num_groups} groups")
    g = wide(x).reshape((n, num_groups, math.prod(x.shape[1:]) // num_groups))
    mean = g.mean(axis=-1, keepdims=True)
    var = g.var(axis=-1, keepdims=True)
    out = ((g - mean) * _ops.rsqrt(var + eps)).reshape(x.shape)
    return _as_inputs(_affine(out, weight, bias, (1, c) + (1,) * (x.ndim - 2)), x, weight, bias)


def instance_norm(x: Tensor, weight: Optional[Tensor] = None, bias: Optional[Tensor] = None,
                  eps: float = 1e-5) -> Tensor:
    return group_norm(x, x.shape[1], weight, bias, eps)


def normalize(x: Tensor, p: float = 2.0, dim: int = 1, eps: float = 1e-12) -> Tensor:
    x = to_tensor(x)
    h = wide(x)
    return _as_inputs(h / _ops.maximum(_ops.norm(h, p, axis=dim, keepdims=True), eps), x)


# --------------------------------------------------------------------------- #
# attention / similarity
# --------------------------------------------------------------------------- #
def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, attn_mask: Optional[Tensor] = None,
                                 dropout_p: float = 0.0, is_causal: bool = False,
                                 scale: Optional[float] = None, key: Any = None) -> Tensor:
    """``softmax(q @ k^T * scale + mask) @ v`` over the last two axes.

    ``attn_mask`` may be boolean (``True`` = may attend) or additive float. Without
    dropout this runs as one fused, memory-efficient primitive (``ops.attention``),
    which also accepts fewer key/value heads than query heads (grouped-query
    attention). With ``is_causal`` and ``Lq < Lk`` the queries are the *last* ``Lq``
    positions (the KV-cache convention).
    """
    d = q.shape[-1]
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    if dropout_p == 0.0:
        from ..ops.attention import attention

        return attention(to_tensor(q), to_tensor(k), to_tensor(v),
                         None if attn_mask is None else to_tensor(attn_mask), scale, is_causal)
    scores = (q @ k.swapaxes(-1, -2)) * scale
    neg = float(np.finfo(scores.dtype).min) if scores.dtype.kind == "f" else -1e9
    if is_causal:
        n_q, n_k = q.shape[-2], k.shape[-2]
        causal = _ops.tril(_ops.ones((n_q, n_k), dtype=np.bool_), n_k - n_q)
        scores = _ops.where(causal, scores, neg)
    if attn_mask is not None:
        attn_mask = to_tensor(attn_mask)
        if attn_mask.dtype == np.bool_:
            scores = _ops.where(attn_mask, scores, neg)
        else:
            scores = scores + attn_mask
    attn = _ops.softmax(scores, -1)
    if dropout_p > 0.0:
        attn = dropout(attn, dropout_p, True, key=key)
    return attn @ v


def cosine_similarity(a: Tensor, b: Tensor, dim: int = 1, eps: float = 1e-8) -> Tensor:
    a, b = to_tensor(a), to_tensor(b)
    x, y = wide(a), wide(b)
    num = (x * y).sum(axis=dim)
    den = _ops.maximum(_ops.norm(x, axis=dim) * _ops.norm(y, axis=dim), eps)
    return _as_inputs(num / den, a, b)


def pairwise_distance(a: Tensor, b: Tensor, p: float = 2.0, eps: float = 1e-6) -> Tensor:
    return _ops.norm(a - b + eps, p, axis=-1)


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #
def _reduce(loss: Tensor, reduction: str) -> Tensor:
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"invalid reduction {reduction!r}")


def mse_loss(input: Tensor, target: Any, reduction: str = "mean") -> Tensor:  # noqa: A002
    d = input - to_tensor(target)
    return _reduce(d * d, reduction)


def l1_loss(input: Tensor, target: Any, reduction: str = "mean") -> Tensor:  # noqa: A002
    return _reduce(_ops.abs(input - to_tensor(target)), reduction)


def smooth_l1_loss(input: Tensor, target: Any, reduction: str = "mean", beta: float = 1.0) -> Tensor:  # noqa: A002
    d = _ops.abs(input - to_tensor(target))
    if beta == 0:
        return _reduce(d, reduction)
    loss = _ops.where(d < beta, d * d * (0.5 / beta), d - 0.5 * beta)
    return _reduce(loss, reduction)


def huber_loss(input: Tensor, target: Any, reduction: str = "mean", delta: float = 1.0) -> Tensor:  # noqa: A002
    d = _ops.abs(input - to_tensor(target))
    loss = _ops.where(d < delta, d * d * 0.5, (d - 0.5 * delta) * delta)
    return _reduce(loss, reduction)


def _class_last(x: Tensor) -> Tensor:
    return _ops.moveaxis(x, 1, -1) if x.ndim > 2 else x


def nll_loss(log_probs: Tensor, target: Any, weight: Optional[Tensor] = None, ignore_index: int = -100,
             reduction: str = "mean") -> Tensor:
    """Negative log-likelihood; class axis is 1 (or last for 1-D/2-D inputs)."""
    logp = _class_last(to_tensor(log_probs))
    t = to_tensor(target)
    valid = t != ignore_index
    t_safe = _ops.where(valid, t, 0)
    picked = _ops.take_along_axis(logp, t_safe.unsqueeze(-1), -1).squeeze(-1)
    w = valid.astype(logp.dtype)
    if weight is not None:
        w = w * to_tensor(weight).astype(logp.dtype)[t_safe]
    loss = -picked * w
    if reduction == "mean":
        return loss.sum() / w.sum()
    return _reduce(loss, reduction)


def cross_entropy(input: Tensor, target: Any, weight: Optional[Tensor] = None,  # noqa: A002
                  ignore_index: int = -100, reduction: str = "mean", label_smoothing: float = 0.0) -> Tensor:
    """Cross entropy between logits ``input`` (class axis 1) and class indices or probabilities."""
    logits = to_tensor(input)
    target = to_tensor(target)
    logp = _class_last(_ops.log_softmax(logits, 1 if logits.ndim > 1 else 0))
    n_classes = logp.shape[-1]
    if target.dtype.kind == "f" and target.shape == logits.shape:  # soft labels
        t = _class_last(target)
        if label_smoothing > 0:
            t = t * (1.0 - label_smoothing) + label_smoothing / n_classes
        per_class = -(t * logp)
        if weight is not None:
            per_class = per_class * to_tensor(weight)
        return _reduce(per_class.sum(axis=-1), reduction)
    valid = target != ignore_index
    t_safe = _ops.where(valid, target, 0)
    nll = -_ops.take_along_axis(logp, t_safe.unsqueeze(-1), -1).squeeze(-1)
    w = valid.astype(logp.dtype)
    if weight is not None:
        wt = to_tensor(weight).astype(logp.dtype)
        w = w * wt[t_safe]
    loss = nll * w
    if label_smoothing > 0:
        if weight is not None:
            smooth = -(logp * wt).sum(axis=-1) / n_classes
        else:
            smooth = -logp.mean(axis=-1)
        loss = loss * (1.0 - label_smoothing) + smooth * valid.astype(logp.dtype) * label_smoothing
    if reduction == "mean":
        return loss.sum() / w.sum()
    return _reduce(loss, reduction)


def binary_cross_entropy(input: Tensor, target: Any, weight: Optional[Tensor] = None,  # noqa: A002
                         reduction: str = "mean") -> Tensor:
    t = to_tensor(target)
    log_p = _ops.clip(_ops.log(input), -100.0, None)
    log_1mp = _ops.clip(_ops.log(1.0 - input), -100.0, None)
    loss = -(t * log_p + (1.0 - t) * log_1mp)
    if weight is not None:
        loss = loss * weight
    return _reduce(loss, reduction)


def binary_cross_entropy_with_logits(input: Tensor, target: Any, weight: Optional[Tensor] = None,  # noqa: A002
                                     reduction: str = "mean", pos_weight: Optional[Tensor] = None) -> Tensor:
    z = to_tensor(input)
    t = to_tensor(target)
    log_term = _ops.log1p(_ops.exp(-_ops.abs(z))) + _ops.relu(-z)  # = log(1 + exp(-z)) stably
    if pos_weight is not None:
        lw = (to_tensor(pos_weight) - 1.0) * t + 1.0
        loss = (1.0 - t) * z + lw * log_term
    else:
        loss = (1.0 - t) * z + log_term
    if weight is not None:
        loss = loss * weight
    return _reduce(loss, reduction)


def kl_div(input: Tensor, target: Any, reduction: str = "mean", log_target: bool = False) -> Tensor:  # noqa: A002
    """KL(target || exp(input)) with ``input`` given as log-probabilities."""
    t = to_tensor(target)
    if log_target:
        loss = _ops.exp(t) * (t - input)
    else:
        pos = t > 0
        loss = _ops.where(pos, t * _ops.log(_ops.where(pos, t, 1.0)), 0.0) - t * input
    if reduction == "batchmean":
        return loss.sum() / input.shape[0]
    return _reduce(loss, reduction)


def cosine_embedding_loss(x1: Tensor, x2: Tensor, y: Any, margin: float = 0.0, reduction: str = "mean") -> Tensor:
    cos = cosine_similarity(x1, x2, dim=-1)
    y = to_tensor(y)
    loss = _ops.where(y > 0, 1.0 - cos, _ops.relu(cos - margin))
    return _reduce(loss, reduction)


def margin_ranking_loss(x1: Tensor, x2: Tensor, y: Any, margin: float = 0.0, reduction: str = "mean") -> Tensor:
    return _reduce(_ops.relu(-to_tensor(y) * (x1 - x2) + margin), reduction)


def triplet_margin_loss(anchor: Tensor, positive: Tensor, negative: Tensor, margin: float = 1.0,
                        p: float = 2.0, reduction: str = "mean") -> Tensor:
    d_pos = pairwise_distance(anchor, positive, p)
    d_neg = pairwise_distance(anchor, negative, p)
    return _reduce(_ops.relu(d_pos - d_neg + margin), reduction)


def hinge_embedding_loss(x: Tensor, y: Any, margin: float = 1.0, reduction: str = "mean") -> Tensor:
    y = to_tensor(y)
    return _reduce(_ops.where(y > 0, x, _ops.relu(margin - x)), reduction)


def sigmoid_focal_loss(logits: Tensor, targets: Any, alpha: float = 0.25, gamma: float = 2.0,
                       reduction: str = "mean") -> Tensor:
    """Focal loss for dense binary classification (Lin et al., 2017)."""
    t = to_tensor(targets)
    p = _ops.sigmoid(logits)
    ce = binary_cross_entropy_with_logits(logits, t, reduction="none")
    p_t = p * t + (1.0 - p) * (1.0 - t)
    loss = ce * (1.0 - p_t) ** gamma
    if alpha >= 0:
        loss = (alpha * t + (1.0 - alpha) * (1.0 - t)) * loss
    return _reduce(loss, reduction)


def gaussian_nll_loss(input: Tensor, target: Any, var: Tensor, eps: float = 1e-6,  # noqa: A002
                      reduction: str = "mean", full: bool = False) -> Tensor:
    v = _ops.clip(var, eps, None)
    loss = 0.5 * (_ops.log(v) + (input - to_tensor(target)) ** 2 / v)
    if full:
        loss = loss + 0.5 * math.log(2 * math.pi)
    return _reduce(loss, reduction)


def poisson_nll_loss(input: Tensor, target: Any, log_input: bool = True, eps: float = 1e-8,  # noqa: A002
                     reduction: str = "mean") -> Tensor:
    t = to_tensor(target)
    loss = _ops.exp(input) - t * input if log_input else input - t * _ops.log(input + eps)
    return _reduce(loss, reduction)


# re-export for convenience
linear_op = _L.Linear
