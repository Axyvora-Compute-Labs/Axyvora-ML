"""Post-training weight quantization.

:func:`quantize_dynamic` replaces ``Linear`` / ``Conv2d`` / ``Embedding`` layers
with int8 versions that store symmetric per-output-channel quantized weights and
de-quantize on the fly.  This shrinks model files and resident memory ~4x
(useful for deployment); arithmetic still runs in float32, so expect similar
latency and a small accuracy change.  Exported graphs keep the int8 weights.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Optional

import numpy as np

from . import ops as _ops
from ._tensor import Function, Tensor, _make
from .nn import functional as F
from .nn.modules.layers import Conv2d, Embedding, Linear
from .nn.modules.module import Module

__all__ = ["quantize_tensor", "dequantize_tensor", "QuantizedLinear", "QuantizedConv2d", "QuantizedEmbedding",
           "quantize_dynamic", "model_size_bytes"]


def quantize_tensor(w: Any, axis: int = 0, bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-channel quantization along ``axis``: ``w ~= q * scale``."""
    arr = w.numpy() if isinstance(w, Tensor) else np.asarray(w)
    qmax = 2 ** (bits - 1) - 1
    reduce_axes = tuple(i for i in range(arr.ndim) if i != axis)
    max_abs = np.abs(arr).max(axis=reduce_axes, keepdims=True) if reduce_axes else np.abs(arr)
    scale = np.where(max_abs > 0, max_abs / qmax, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scale), -qmax, qmax).astype(np.int8)
    return q, scale


def dequantize_tensor(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scale


class Dequantize(Function):
    """``q.astype(float32) * scale`` (kept un-folded in exported graphs)."""

    differentiable = False

    @staticmethod
    def forward(ctx, q, scale):
        return q.astype(scale.dtype) * scale


def _dq(q: Tensor, scale: Tensor) -> Tensor:
    return Dequantize.apply(q, scale)


class QuantizedLinear(Module):
    def __init__(self, linear: Linear) -> None:
        super().__init__()
        q, s = quantize_tensor(linear.weight, axis=0)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("qweight", _make(q))
        self.register_buffer("scale", _make(s))
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, _dq(self.qweight, self.scale), self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, dtype=int8"


class QuantizedConv2d(Module):
    def __init__(self, conv: Conv2d) -> None:
        super().__init__()
        if conv.padding_mode != "zeros":
            raise NotImplementedError("only zero padding is supported for quantized convolutions")
        q, s = quantize_tensor(conv.weight, axis=0)
        self.stride, self.padding, self.dilation, self.groups = conv.stride, conv.padding, conv.dilation, conv.groups
        self.register_buffer("qweight", _make(q))
        self.register_buffer("scale", _make(s))
        self.register_buffer("bias", conv.bias.detach() if conv.bias is not None else None)

    def forward(self, x: Tensor) -> Tensor:
        return F.conv2d(x, _dq(self.qweight, self.scale), self.bias, self.stride, self.padding, self.dilation,
                        self.groups)


class QuantizedEmbedding(Module):
    def __init__(self, emb: Embedding) -> None:
        super().__init__()
        q, s = quantize_tensor(emb.weight, axis=0)
        self.register_buffer("qweight", _make(q))
        self.register_buffer("scale", _make(s))
        self.padding_idx = emb.padding_idx

    def forward(self, ids: Any) -> Tensor:
        ids = _ops.as_tensor(ids)
        return _dq(self.qweight[ids], self.scale[ids])


_MAPPING = {Linear: QuantizedLinear, Conv2d: QuantizedConv2d, Embedding: QuantizedEmbedding}


def quantize_dynamic(model: Module, layer_types: Optional[Iterable[type]] = None, inplace: bool = False) -> Module:
    """Return ``model`` with supported layers replaced by int8 weight-only versions."""
    types = tuple(layer_types) if layer_types is not None else (Linear,)
    if not inplace:
        model = copy.deepcopy(model)
    if isinstance(model, types):
        return _MAPPING[type(model)](model)

    def swap(mod: Module) -> None:
        for name, child in list(mod._modules.items()):
            if child is None:
                continue
            if type(child) in _MAPPING and isinstance(child, types):
                mod._modules[name] = _MAPPING[type(child)](child)
            else:
                swap(child)

    swap(model)
    return model


def model_size_bytes(model: Module) -> int:
    """Bytes used by all parameters and persistent buffers."""
    return int(sum(t.nbytes for t in model.state_dict().values()))
