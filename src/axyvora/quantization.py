"""Post-training quantization.

Two kinds, chosen with :func:`quantize` (``mode=``):

* **weight-only** (``"weight_only"``, also :func:`quantize_dynamic`) — ``Linear`` /
  ``Conv2d`` / ``Embedding`` weights are stored as symmetric per-output-channel int8 and
  de-quantised on the fly: ~4x smaller files and memory, float32 arithmetic.
* **int8 arithmetic** (``"dynamic"`` / ``"static"``) — ``Linear`` layers become
  :class:`Int8QuantizedLinear`: activations are quantised to int8 (per row at run time,
  or with a static per-tensor scale calibrated on sample data), multiplied with the int8
  weights with exact integer accumulation, and rescaled (see
  :mod:`axyvora.ops.quant`). Other layers stay in float32.

Exported ``.axm`` / ONNX graphs keep the int8 weights (and, for int8 arithmetic, the
integer matrix products: ONNX ``MatMulInteger``).
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Optional

import numpy as np

from . import ops as _ops
from ._tensor import Tensor, _make
from .nn import functional as F
from .nn.modules.layers import Conv2d, Embedding, Linear
from .nn.modules.module import Module
from .ops.quant import Dequantize, Int8Linear

__all__ = ["quantize_tensor", "dequantize_tensor", "QuantizedLinear", "QuantizedConv2d", "QuantizedEmbedding",
           "Int8QuantizedLinear", "quantize", "quantize_dynamic", "model_size_bytes", "Dequantize", "Int8Linear"]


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
        return _dq(_ops._lookup(self.qweight, ids), self.scale[ids])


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


class Int8QuantizedLinear(Module):
    """``Linear`` computed in int8 arithmetic (see module docstring).

    ``act_scale == 0`` means dynamic per-row activation scales; a positive value is a
    static per-tensor scale (set by calibration in :func:`quantize` with ``mode="static"``).
    """

    def __init__(self, linear: Linear, act_scale: float = 0.0) -> None:
        super().__init__()
        q, s = quantize_tensor(linear.weight, axis=0)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("qweight", _make(q))
        self.register_buffer("w_scale", _make(s.reshape(-1).astype(np.float32)))
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.act_scale = float(act_scale)

    def forward(self, x: Tensor) -> Tensor:
        x = _ops.as_tensor(x)
        if x.dtype != np.float32:
            x = x.astype(np.float32)
        extra = (self.bias,) if self.bias is not None else ()
        return Int8Linear.apply(x, self.qweight, self.w_scale, *extra, act_scale=self.act_scale)

    def extra_repr(self) -> str:
        kind = f"static act_scale={self.act_scale:.4g}" if self.act_scale > 0 else "dynamic activations"
        return f"in_features={self.in_features}, out_features={self.out_features}, int8 arithmetic, {kind}"


def _calibrate(model: Module, data: Iterable[Any], percentile: float) -> dict[int, float]:
    """max |activation| (or a percentile) at the input of every Linear, over the calibration data."""
    from ._state import no_grad

    seen: dict[int, list[np.ndarray]] = {}
    handles = []
    for m in model.modules():
        if type(m) is Linear:
            def hook(mod: Module, args: tuple, _id: int = id(m)) -> None:
                seen.setdefault(_id, []).append(np.abs(np.asarray(args[0].numpy() if isinstance(args[0], Tensor)
                                                                  else args[0])).ravel())
            handles.append(m.register_forward_pre_hook(hook))
    was_training = model.training
    model.eval()
    try:
        with no_grad():
            for batch in data:
                model(*(batch if isinstance(batch, (tuple, list)) else (batch,)))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return {k: float(np.percentile(np.concatenate(v), percentile)) / 127.0 for k, v in seen.items()}


def quantize(model: Module, dtype: str = "int8", mode: str = "dynamic", calibration_data: Optional[Iterable] = None,
             percentile: float = 99.99, inplace: bool = False) -> Module:
    """Quantize ``model`` for inference.

    Args:
        dtype: only ``"int8"`` is supported.
        mode: ``"dynamic"`` (int8 arithmetic, activation scales computed per row at run
            time), ``"static"`` (int8 arithmetic with activation scales calibrated on
            ``calibration_data`` — an iterable of input batches — using the given
            ``percentile`` of ``|x|``), or ``"weight_only"`` (int8 storage, float compute;
            also quantizes Conv2d / Embedding weights).
    """
    if dtype != "int8":
        raise ValueError("only dtype='int8' is supported")
    if mode == "weight_only":
        return quantize_dynamic(model, layer_types=(Linear, Conv2d, Embedding), inplace=inplace)
    if mode not in ("dynamic", "static"):
        raise ValueError("mode must be 'dynamic', 'static' or 'weight_only'")
    scales: dict[int, float] = {}
    if mode == "static":
        if calibration_data is None:
            raise ValueError("mode='static' needs calibration_data (an iterable of input batches)")
        scales = _calibrate(model, calibration_data, percentile)
    if not inplace:
        ids = {id(m): k for k, m in enumerate(model.modules())}
        model = copy.deepcopy(model)
        scales = {id(m): scales[orig] for m, orig in zip(model.modules(), ids) if orig in scales}
    if type(model) is Linear:
        return Int8QuantizedLinear(model, scales.get(id(model), 0.0))

    def swap(mod: Module) -> None:
        for name, child in list(mod._modules.items()):
            if type(child) is Linear:
                mod._modules[name] = Int8QuantizedLinear(child, scales.get(id(child), 0.0))
            elif child is not None:
                swap(child)

    swap(model)
    return model
