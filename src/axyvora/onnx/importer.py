"""Import ONNX models into Axyvora.

:func:`load` turns an ONNX file into an :class:`OnnxModel`, a regular
``nn.Module`` whose forward pass evaluates the ONNX graph with Axyvora
primitives.  Floating-point initializers become trainable ``Parameter``s, so an
imported model can be run, differentiated, fine-tuned and re-exported.

:func:`load_session` goes one step further and traces the module into an
:class:`~axyvora.deploy.InferenceSession` (the same runtime that executes
``.axm`` files), keeping dynamic dimensions such as the batch size dynamic.

Shape computations (``Shape -> Gather -> Concat -> Reshape`` chains, as emitted
by most exporters) are evaluated eagerly in NumPy outside the tracer; the
resulting sizes reach primitives as attributes, which is what lets
``ax.export`` recover them as symbolic expressions of the dynamic dimensions.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from .._state import no_grad
from .._tensor import OP_REGISTRY, Parameter, Tensor, _make
from ..jit.tracer import trace_scope
from ..nn.modules.module import Module, ParameterDict
from ..ops._helpers import wide
from ._proto import ONNX_TO_NP, AttrType, decode, tensor_to_numpy

__all__ = ["load", "load_session", "load_program", "OnnxModel", "OnnxImportError", "supported_onnx_ops"]


class OnnxImportError(RuntimeError):
    """The ONNX model uses an operator or feature Axyvora cannot import."""


def _ap(op: str, *ts: Tensor, **attrs: Any) -> Tensor:
    return OP_REGISTRY[op].apply(*ts, **attrs)


def _t(v: Any) -> Tensor:
    return v if isinstance(v, Tensor) else _make(np.asarray(v))


def _np(v: Any) -> np.ndarray:
    return v.numpy() if isinstance(v, Tensor) else np.asarray(v)


def _ints(v: Any) -> list[int]:
    return [int(i) for i in _np(v).reshape(-1)]


# --------------------------------------------------------------------------- #
# node attributes
# --------------------------------------------------------------------------- #
def _attr_value(a: dict, base_dir: str) -> Any:
    t = a.get("type", AttrType.UNDEFINED)
    if t == AttrType.FLOAT or (t == AttrType.UNDEFINED and "f" in a):
        return float(a.get("f", 0.0))
    if t == AttrType.INT or (t == AttrType.UNDEFINED and "i" in a):
        return int(a.get("i", 0))
    if t == AttrType.STRING or (t == AttrType.UNDEFINED and "s" in a):
        return a.get("s", b"").decode("utf-8")
    if t == AttrType.TENSOR:
        return tensor_to_numpy(a["t"], base_dir)
    if t == AttrType.FLOATS:
        return [float(v) for v in a["floats"]]
    if t == AttrType.INTS:
        return [int(v) for v in a["ints"]]
    if t == AttrType.STRINGS:
        return [s.decode("utf-8") for s in a["strings"]]
    if t in (AttrType.GRAPH, AttrType.GRAPHS):
        raise OnnxImportError("control-flow operators with sub-graphs (If/Loop/Scan) are not supported")
    raise OnnxImportError(f"unsupported attribute type {t} for {a.get('name')!r}")


class _Node:
    __slots__ = ("op", "inputs", "outputs", "attrs", "name")

    def __init__(self, proto: dict, base_dir: str) -> None:
        self.op = proto.get("op_type", "")
        if proto.get("domain", "") not in ("", "ai.onnx"):
            raise OnnxImportError(f"operator {proto.get('domain')}::{self.op} is not in the default ONNX domain")
        self.inputs = list(proto.get("input", []))
        self.outputs = list(proto.get("output", []))
        self.name = proto.get("name", "") or self.op
        self.attrs = {a["name"]: _attr_value(a, base_dir) for a in proto.get("attribute", [])}


class _Ctx:
    """Per-node information handed to kernels."""

    __slots__ = ("node", "opset", "n_outputs")

    def __init__(self, node: _Node, opset: int) -> None:
        self.node, self.opset = node, opset
        self.n_outputs = sum(1 for o in node.outputs if o)


Kernel = Callable[[_Ctx, list, dict], Any]
_KERNELS: dict[str, Kernel] = {}


def _k(*names: str) -> Callable[[Kernel], Kernel]:
    def deco(fn: Kernel) -> Kernel:
        for n in names:
            _KERNELS[n] = fn
        return fn

    return deco


def supported_onnx_ops() -> list[str]:
    """ONNX operator types (default domain) that :func:`load` can import."""
    return sorted(_KERNELS)


# --------------------------------------------------------------------------- #
# element-wise
# --------------------------------------------------------------------------- #
_UNARY = {"Abs": "Abs", "Neg": "Neg", "Exp": "Exp", "Log": "Log", "Sqrt": "Sqrt", "Reciprocal": "Reciprocal",
          "Sin": "Sin", "Cos": "Cos", "Tan": "Tan", "Tanh": "Tanh", "Sigmoid": "Sigmoid", "Relu": "Relu",
          "Floor": "Floor", "Ceil": "Ceil", "Sign": "Sign", "Erf": "Erf", "Atan": "Arctan", "IsNaN": "IsNan",
          "Not": "LogicalNot"}


def _unary(op: str) -> Kernel:
    return lambda c, ins, a: _ap(op, ins[0])


for _onnx, _op in _UNARY.items():
    _KERNELS[_onnx] = _unary(_op)


@_k("Identity")
def _identity(c: _Ctx, ins: list, a: dict) -> Any:
    return ins[0]


@_k("Round")
def _round(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("Round", ins[0], decimals=0)


_BINARY = {"Add": "Add", "Sub": "Sub", "Mul": "Mul", "Equal": "Equal", "Less": "Less",
           "LessOrEqual": "LessEqual", "Greater": "Greater", "GreaterOrEqual": "GreaterEqual", "And": "LogicalAnd",
           "Or": "LogicalOr", "Xor": "LogicalXor"}


def _binary(op: str) -> Kernel:
    return lambda c, ins, a: _ap(op, ins[0], ins[1])


for _onnx, _op in _BINARY.items():
    _KERNELS[_onnx] = _binary(_op)


@_k("Div")
def _div(c: _Ctx, ins: list, a: dict) -> Any:
    x, y = ins
    if x.dtype.kind in "iu":  # ONNX integer division truncates toward zero; in integers, so it is exact
        q = _ap("FloorDivide", x, y)
        if x.dtype.kind == "u":
            return q
        up = _ap("LogicalAnd", _ap("NotEqual", _ap("Remainder", x, y), _zero(x)), _signs_differ(x, y))
        return _ap("Where", up, _ap("Add", q, _t(np.ones((), x.dtype))), q)
    return _ap("Div", x, y)


def _zero(x: Tensor) -> Tensor:
    return _t(np.zeros((), x.dtype))


def _signs_differ(x: Tensor, y: Tensor) -> Tensor:
    return _ap("NotEqual", _ap("Less", x, _zero(x)), _ap("Less", y, _zero(y)))


@_k("Pow")
def _pow(c: _Ctx, ins: list, a: dict) -> Any:
    x, y = ins  # the result has the type of the base, also for x ** 2 with an int64 exponent
    if x.dtype.kind == "f":
        return _ap("Pow", x, _cast_to(y, x.dtype))
    return _cast_to(_ap("Pow", x, y), x.dtype)


@_k("Mod")
def _mod(c: _Ctx, ins: list, a: dict) -> Any:
    x, y = ins
    if not a.get("fmod", 0):
        return _ap("Remainder", x, y)
    if x.dtype.kind == "f":  # C fmod: sign follows the dividend
        q = _ap("Div", x, y)
        q = _ap("Where", _ap("Less", q, _t(np.zeros((), x.dtype))), _ap("Ceil", q), _ap("Floor", q))
        return _ap("Sub", x, _ap("Mul", q, y))
    r = _ap("Remainder", x, y)
    fix = _ap("LogicalAnd", _ap("NotEqual", r, _zero(x)), _signs_differ(x, y))
    return _ap("Where", fix, _ap("Sub", r, y), r)


def _variadic(op: str) -> Kernel:
    def k(c: _Ctx, ins: list, a: dict) -> Any:
        out = ins[0]
        for x in ins[1:]:
            out = _ap(op, out, x)
        return out

    return k


_KERNELS["Max"] = _variadic("Maximum")
_KERNELS["Min"] = _variadic("Minimum")
_KERNELS["Sum"] = _variadic("Add")


@_k("Mean")
def _mean_variadic(c: _Ctx, ins: list, a: dict) -> Any:
    out = _variadic("Add")(c, ins, a)
    return _ap("Div", out, _t(np.asarray(len(ins), dtype=out.dtype)))


@_k("Where")
def _where(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("Where", ins[0], ins[1], ins[2])


@_k("IsInf")
def _isinf(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    inf = _ap("IsInf", x)
    zero = _t(np.zeros((), x.dtype))
    if not a.get("detect_negative", 1):
        inf = _ap("LogicalAnd", inf, _ap("Greater", x, zero))
    if not a.get("detect_positive", 1):
        inf = _ap("LogicalAnd", inf, _ap("Less", x, zero))
    return inf


@_k("Cast")
def _cast(c: _Ctx, ins: list, a: dict) -> Any:
    to = a["to"]
    if to == 16:  # bfloat16: computed in float32
        to = 1
    if to not in ONNX_TO_NP:
        raise OnnxImportError(f"Cast to ONNX type {to} is not supported")
    return _cast_to(ins[0], ONNX_TO_NP[to])


def _cast_to(x: Tensor, dt: np.dtype) -> Tensor:
    if x.dtype == dt:
        return x
    if x.dtype.kind == "f" and dt.kind == "f":
        return _ap("Cast", x, dtype=dt)
    return _ap("CastNoGrad", x, dtype=dt)


@_k("CastLike")
def _cast_like(c: _Ctx, ins: list, a: dict) -> Any:
    return _cast_to(ins[0], ins[1].dtype)


@_k("Clip")
def _clip(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    lo = ins[1] if len(ins) > 1 and ins[1] is not None else a.get("min")
    hi = ins[2] if len(ins) > 2 and ins[2] is not None else a.get("max")
    lo = None if lo is None else _np(lo).item()
    hi = None if hi is None else _np(hi).item()
    if lo is None and hi is None:
        return x
    return _ap("Clip", x, min=lo, max=hi)


# --------------------------------------------------------------------------- #
# activations
# --------------------------------------------------------------------------- #
@_k("LeakyRelu")
def _leaky_relu(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("LeakyRelu", ins[0], negative_slope=float(a.get("alpha", 0.01)))


@_k("Elu")
def _elu(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("Elu", ins[0], alpha=float(a.get("alpha", 1.0)))


@_k("Selu")
def _selu(c: _Ctx, ins: list, a: dict) -> Any:
    alpha, gamma = float(a.get("alpha", 1.67326319217681884765625)), float(a.get("gamma", 1.05070102214813232421875))
    e = _ap("Elu", ins[0], alpha=alpha)
    return _ap("Mul", e, _t(np.asarray(gamma, dtype=ins[0].dtype)))


@_k("Softplus")
def _softplus(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("Softplus", ins[0], beta=1.0, threshold=math.inf)


@_k("Softsign")
def _softsign(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    return _ap("Div", x, _ap("Add", _ap("Abs", x), _t(np.ones((), x.dtype))))


def _hard_sigmoid(x: Tensor, alpha: float, beta: float) -> Tensor:
    y = _ap("Add", _ap("Mul", x, _t(np.asarray(alpha, x.dtype))), _t(np.asarray(beta, x.dtype)))
    return _ap("Clip", y, min=0.0, max=1.0)


@_k("HardSigmoid")
def _hardsigmoid(c: _Ctx, ins: list, a: dict) -> Any:
    return _hard_sigmoid(ins[0], float(a.get("alpha", 0.2)), float(a.get("beta", 0.5)))


@_k("HardSwish")
def _hardswish(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("Mul", ins[0], _hard_sigmoid(ins[0], 1.0 / 6.0, 0.5))


@_k("PRelu")
def _prelu(c: _Ctx, ins: list, a: dict) -> Any:
    x, slope = ins
    zero = _t(np.zeros((), x.dtype))
    return _ap("Add", _ap("Maximum", x, zero), _ap("Mul", slope, _ap("Minimum", x, zero)))


@_k("Gelu")
def _gelu(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("Gelu", ins[0], approximate=a.get("approximate", "none"))


def _two_d(shape: tuple, axis: int) -> tuple:
    """``shape`` as a matrix with the axes before ``axis`` as rows."""
    rows = math.prod(shape[:axis])
    return rows, -1 if rows else math.prod(shape[axis:])  # NumPy cannot infer a size next to a 0


def _softmax_like(op: str) -> Kernel:
    def k(c: _Ctx, ins: list, a: dict) -> Any:
        x = ins[0]
        if c.opset >= 13:
            return _ap(op, x, axis=int(a.get("axis", -1)) % max(x.ndim, 1))
        axis = int(a.get("axis", 1)) % max(x.ndim, 1)  # opset < 13: coerce to 2-D at `axis`
        shape = x.shape
        flat = _ap("Reshape", x, shape=_two_d(shape, axis))
        return _ap("Reshape", _ap(op, flat, axis=1), shape=tuple(shape))

    return k


_KERNELS["Softmax"] = _softmax_like("Softmax")
_KERNELS["LogSoftmax"] = _softmax_like("LogSoftmax")


# --------------------------------------------------------------------------- #
# linear algebra
# --------------------------------------------------------------------------- #
@_k("MatMul")
def _matmul(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("MatMul", ins[0], ins[1])


@_k("Gemm")
def _gemm(c: _Ctx, ins: list, a: dict) -> Any:
    x, w = ins[0], ins[1]
    bias = ins[2] if len(ins) > 2 else None
    alpha, beta = float(a.get("alpha", 1.0)), float(a.get("beta", 1.0))
    if a.get("transA", 0):
        x = _ap("Transpose", x, axes=(1, 0))
    if a.get("transB", 0) and alpha == 1.0 and (bias is None or beta == 1.0):
        return _ap("Linear", x, w, bias) if bias is not None else _ap("Linear", x, w)
    if a.get("transB", 0):
        w = _ap("Transpose", w, axes=(1, 0))
    y = _ap("MatMul", x, w)
    if alpha != 1.0:
        y = _ap("Mul", y, _t(np.asarray(alpha, y.dtype)))
    if bias is not None:
        if beta != 1.0:
            bias = _ap("Mul", bias, _t(np.asarray(beta, bias.dtype)))
        y = _ap("Add", y, bias)
    return y


@_k("Einsum")
def _einsum(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("Einsum", *ins, subscripts=a["equation"])


@_k("Det")
def _det(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("Det", ins[0])


# --------------------------------------------------------------------------- #
# convolution / pooling / normalisation
# --------------------------------------------------------------------------- #
def _spatial(x: Tensor, n_spatial: int, op: str) -> None:
    if n_spatial not in (1, 2):
        raise OnnxImportError(f"{op}: only 1-D and 2-D inputs are supported (got {n_spatial}-D)")


def _resolve_pads(a: dict, in_hw: Sequence[int], kernel: Sequence[int], strides: Sequence[int],
                  dilations: Sequence[int], op: str) -> list[int]:
    """ONNX ``pads`` ([b0, b1, e0, e1]) honouring ``auto_pad``."""
    n = len(kernel)
    auto = a.get("auto_pad", "NOTSET")
    if auto in ("NOTSET", ""):
        pads = list(a.get("pads", [0] * (2 * n)))
        return pads
    if auto == "VALID":
        return [0] * (2 * n)
    if auto in ("SAME_UPPER", "SAME_LOWER"):
        begins, ends = [], []
        for size, k, s, d in zip(in_hw, kernel, strides, dilations):
            out = -(-size // s)
            total = max(0, (out - 1) * s + (k - 1) * d + 1 - size)
            small, big = total // 2, total - total // 2
            begins.append(small if auto == "SAME_UPPER" else big)
            ends.append(big if auto == "SAME_UPPER" else small)
        return begins + ends
    raise OnnxImportError(f"{op}: unsupported auto_pad {auto!r}")


def _to2d(pads: list[int], n: int) -> tuple[int, int, int, int]:
    if n == 1:
        return (0, 0, pads[0], pads[1])
    return (pads[0], pads[2], pads[1], pads[3])  # (top, bottom, left, right)


@_k("Conv")
def _conv(c: _Ctx, ins: list, a: dict) -> Any:
    x, w = ins[0], ins[1]
    bias = ins[2] if len(ins) > 2 else None
    n = x.ndim - 2
    _spatial(x, n, "Conv")
    kernel = list(a.get("kernel_shape", w.shape[2:]))
    strides = list(a.get("strides", [1] * n))
    dil = list(a.get("dilations", [1] * n))
    pads = _resolve_pads(a, x.shape[2:], kernel, strides, dil, "Conv")
    if n == 1:
        x, w = _ap("ExpandDims", x, axis=2), _ap("ExpandDims", w, axis=2)
        strides, dil = [1] + strides, [1] + dil
    y = _ap("Conv2d", x, w, stride=tuple(strides), padding=_to2d(pads, n), dilation=tuple(dil),
            groups=int(a.get("group", 1)))
    if n == 1:
        y = _ap("Squeeze", y, axis=(2,))
    if bias is not None:
        y = _ap("Add", y, _ap("Reshape", bias, shape=(1, -1) + (1,) * n))
    return y


@_k("ConvTranspose")
def _conv_transpose(c: _Ctx, ins: list, a: dict) -> Any:
    x, w = ins[0], ins[1]
    bias = ins[2] if len(ins) > 2 else None
    n = x.ndim - 2
    _spatial(x, n, "ConvTranspose")
    if "output_shape" in a or a.get("auto_pad", "NOTSET") not in ("NOTSET", ""):
        raise OnnxImportError("ConvTranspose: output_shape / auto_pad are not supported; use explicit pads")
    strides = list(a.get("strides", [1] * n))
    dil = list(a.get("dilations", [1] * n))
    pads = list(a.get("pads", [0] * (2 * n)))
    opad = list(a.get("output_padding", [0] * n))
    if n == 1:
        x, w = _ap("ExpandDims", x, axis=2), _ap("ExpandDims", w, axis=2)
        strides, dil, opad = [1] + strides, [1] + dil, [0] + opad
    y = _ap("ConvTranspose2d", x, w, stride=tuple(strides), padding=_to2d(pads, n), dilation=tuple(dil),
            groups=int(a.get("group", 1)), output_padding=tuple(opad))
    if n == 1:
        y = _ap("Squeeze", y, axis=(2,))
    if bias is not None:
        y = _ap("Add", y, _ap("Reshape", bias, shape=(1, -1) + (1,) * n))
    return y


def _pool(kind: str) -> Kernel:
    def k(c: _Ctx, ins: list, a: dict) -> Any:
        x = ins[0]
        n = x.ndim - 2
        _spatial(x, n, kind)
        if c.n_outputs > 1:
            raise OnnxImportError(f"{kind}: the Indices output is not supported")
        kernel = list(a["kernel_shape"])
        strides = list(a.get("strides", [1] * n))
        if any(d != 1 for d in a.get("dilations", [1] * n)):
            raise OnnxImportError(f"{kind}: dilated pooling is not supported")
        pads = _resolve_pads(a, x.shape[2:], kernel, strides, [1] * n, kind)
        if a.get("ceil_mode", 0):
            for i in range(n):
                size = x.shape[2 + i] + pads[i] + pads[n + i] - kernel[i]
                if size % strides[i]:
                    raise OnnxImportError(f"{kind}: ceil_mode=1 changes the output size here; not supported")
        if n == 1:
            x = _ap("ExpandDims", x, axis=2)
            kernel, strides = [1] + kernel, [1] + strides
        pad4 = _to2d(pads, n)
        if kind == "MaxPool":
            y = _ap("MaxPool2d", x, kernel_size=tuple(kernel), stride=tuple(strides), padding=pad4)
        else:
            y = _ap("AvgPool2d", x, kernel_size=tuple(kernel), stride=tuple(strides), padding=pad4)
            if any(pads) and not a.get("count_include_pad", 0):
                ones = _ap("FullLike", x, fill_value=1.0, dtype=None)
                cnt = _ap("AvgPool2d", ones, kernel_size=tuple(kernel), stride=tuple(strides), padding=pad4)
                y = _ap("Div", y, cnt)
        if n == 1:
            y = _ap("Squeeze", y, axis=(2,))
        return y

    return k


_KERNELS["MaxPool"] = _pool("MaxPool")
_KERNELS["AveragePool"] = _pool("AveragePool")


@_k("GlobalAveragePool")
def _gap(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    return _ap("Mean", x, axis=tuple(range(2, x.ndim)), keepdims=True)


@_k("GlobalMaxPool")
def _gmp(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    return _ap("Max", x, axis=tuple(range(2, x.ndim)), keepdims=True)


def _channel(v: Tensor, rank: int) -> Tensor:
    return _ap("Reshape", v, shape=(1, -1) + (1,) * (rank - 2))


@_k("BatchNormalization")
def _batch_norm(c: _Ctx, ins: list, a: dict) -> Any:
    if a.get("training_mode", 0) or c.n_outputs > 1:
        raise OnnxImportError("BatchNormalization: only inference mode is supported")
    x, scale, bias, mean, var = ins[:5]
    eps = _t(np.asarray(a.get("epsilon", 1e-5), dtype=x.dtype))
    inv = _ap("Div", scale, _ap("Sqrt", _ap("Add", var, eps)))
    shift = _ap("Sub", bias, _ap("Mul", mean, inv))
    return _ap("Add", _ap("Mul", x, _channel(inv, x.ndim)), _channel(shift, x.ndim))


def _normalize(x: Tensor, axes: tuple, eps: float) -> Tensor:
    dtype = x.dtype
    x = wide(x)
    mu = _ap("Mean", x, axis=axes, keepdims=True)
    var = _ap("Var", x, axis=axes, keepdims=True, ddof=0)
    inv = _ap("Reciprocal", _ap("Sqrt", _ap("Add", var, _t(np.asarray(eps, dtype=x.dtype)))))
    return _cast_to(_ap("Mul", _ap("Sub", x, mu), inv), dtype)


@_k("LayerNormalization")
def _layer_norm(c: _Ctx, ins: list, a: dict) -> Any:
    if c.n_outputs > 1:
        raise OnnxImportError("LayerNormalization: only the first output (Y) is supported")
    x, scale = ins[0], ins[1]
    bias = ins[2] if len(ins) > 2 else None
    axis = int(a.get("axis", -1)) % x.ndim
    y = _ap("Mul", _normalize(x, tuple(range(axis, x.ndim)), float(a.get("epsilon", 1e-5))), scale)
    return _ap("Add", y, bias) if bias is not None else y


@_k("InstanceNormalization")
def _instance_norm(c: _Ctx, ins: list, a: dict) -> Any:
    x, scale, bias = ins
    y = _normalize(x, tuple(range(2, x.ndim)), float(a.get("epsilon", 1e-5)))
    return _ap("Add", _ap("Mul", y, _channel(scale, x.ndim)), _channel(bias, x.ndim))


# --------------------------------------------------------------------------- #
# reductions
# --------------------------------------------------------------------------- #
def _reduce_axes(c: _Ctx, ins: list, a: dict, rank: int) -> Optional[tuple]:
    if len(ins) > 1 and ins[1] is not None:
        axes = _ints(ins[1])
    else:
        axes = a.get("axes")
    if not axes:
        return () if a.get("noop_with_empty_axes", 0) else None
    return tuple(int(v) % rank for v in axes)


def _reduction(build: Callable[[Tensor, Optional[tuple], bool], Tensor]) -> Kernel:
    def k(c: _Ctx, ins: list, a: dict) -> Any:
        x = ins[0]
        axes = _reduce_axes(c, ins, a, max(x.ndim, 1))
        if axes == ():
            return x
        y = build(x, axes, bool(a.get("keepdims", 1)))
        return _cast_to(y, x.dtype)  # NumPy sums int32 in int64

    return k


_KERNELS["ReduceSum"] = _reduction(lambda x, ax, kd: _ap("Sum", x, axis=ax, keepdims=kd))
_KERNELS["ReduceMean"] = _reduction(lambda x, ax, kd: _ap("Mean", x, axis=ax, keepdims=kd))
_KERNELS["ReduceMax"] = _reduction(lambda x, ax, kd: _ap("Max", x, axis=ax, keepdims=kd))
_KERNELS["ReduceMin"] = _reduction(lambda x, ax, kd: _ap("Min", x, axis=ax, keepdims=kd))
_KERNELS["ReduceProd"] = _reduction(lambda x, ax, kd: _ap("Prod", x, axis=ax, keepdims=kd))
_KERNELS["ReduceSumSquare"] = _reduction(lambda x, ax, kd: _ap("Sum", _ap("Mul", x, x), axis=ax, keepdims=kd))
_KERNELS["ReduceL1"] = _reduction(lambda x, ax, kd: _ap("Sum", _ap("Abs", x), axis=ax, keepdims=kd))
_KERNELS["ReduceL2"] = _reduction(
    lambda x, ax, kd: _ap("Sqrt", _ap("Sum", _ap("Mul", x, x), axis=ax, keepdims=kd)))
_KERNELS["ReduceLogSum"] = _reduction(lambda x, ax, kd: _ap("Log", _ap("Sum", x, axis=ax, keepdims=kd)))
_KERNELS["ReduceLogSumExp"] = _reduction(lambda x, ax, kd: _ap("LogSumExp", x, axis=ax, keepdims=kd))


def _arg(op: str) -> Kernel:
    def k(c: _Ctx, ins: list, a: dict) -> Any:
        x = ins[0]
        axis = int(a.get("axis", 0)) % max(x.ndim, 1)
        keep = bool(a.get("keepdims", 1))
        if a.get("select_last_index", 0):
            n = x.shape[axis]
            idx = _ap(op, _ap("Flip", x, axis=(axis,)), axis=axis, keepdims=keep)
            return _ap("Sub", _t(np.asarray(n - 1, dtype=np.int64)), _cast_to(idx, np.dtype(np.int64)))
        return _cast_to(_ap(op, x, axis=axis, keepdims=keep), np.dtype(np.int64))

    return k


_KERNELS["ArgMax"] = _arg("ArgMax")
_KERNELS["ArgMin"] = _arg("ArgMin")


@_k("TopK")
def _topk(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    k = _ints(ins[1])[0] if len(ins) > 1 and ins[1] is not None else int(a["k"])
    axis = int(a.get("axis", -1)) % x.ndim
    # always sorted: also a valid result when the model asks for sorted=0. The sort is stable: ties keep the lower
    # index first
    if not a.get("largest", 1):
        order = _ap("ArgSort", x, axis=axis, descending=False)
    elif x.dtype.kind == "f":
        order = _ap("ArgSort", _ap("Neg", x), axis=axis, descending=False)
    else:  # -x does not exist for unsigned numbers and the smallest integer: sort the reversed input instead
        order = _ap("ArgSort", _ap("Flip", x, axis=(axis,)), axis=axis, descending=True)
        order = _ap("Sub", _t(np.asarray(x.shape[axis] - 1, order.dtype)), order)
    spec = tuple(slice(None) for _ in range(axis)) + (slice(0, k),)
    idx = order[spec]
    vals = _ap("TakeAlongAxis", x, idx, axis=axis)
    return [vals, _cast_to(idx, np.dtype(np.int64))]


@_k("CumSum")
def _cumsum(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    axis = _ints(ins[1])[0] % x.ndim
    if a.get("reverse", 0):
        x = _ap("Flip", x, axis=(axis,))
    y = _cast_to(_ap("Cumsum", x, axis=axis), x.dtype)
    if a.get("exclusive", 0):
        y = _ap("Sub", y, x)
    if a.get("reverse", 0):
        y = _ap("Flip", y, axis=(axis,))
    return y


# --------------------------------------------------------------------------- #
# shape manipulation
# --------------------------------------------------------------------------- #
@_k("Shape")
def _shape(c: _Ctx, ins: list, a: dict) -> Any:
    shape = np.asarray(ins[0].shape, dtype=np.int64)
    start, end = a.get("start", 0), a.get("end")
    return shape[start:end]


@_k("Size")
def _size(c: _Ctx, ins: list, a: dict) -> Any:
    return np.asarray(int(np.prod(ins[0].shape, dtype=np.int64)), dtype=np.int64)


@_k("Reshape")
def _reshape(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    shape = _ints(ins[1]) if len(ins) > 1 else list(a["shape"])
    if not a.get("allowzero", 0):
        shape = [x.shape[i] if s == 0 else s for i, s in enumerate(shape)]
    return _ap("Reshape", x, shape=tuple(shape))


@_k("Flatten")
def _flatten(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    axis = int(a.get("axis", 1))
    if axis < 0:  # from the end, where axis == rank is allowed too: (everything, 1)
        axis += x.ndim
    return _ap("Reshape", x, shape=_two_d(x.shape, axis))


@_k("Transpose")
def _transpose(c: _Ctx, ins: list, a: dict) -> Any:
    perm = a.get("perm")
    return _ap("Transpose", ins[0], axes=tuple(perm) if perm is not None else None)


def _axes_arg(ins: list, a: dict) -> Optional[list[int]]:
    if len(ins) > 1 and ins[1] is not None:
        return _ints(ins[1])
    return a.get("axes")


@_k("Unsqueeze")
def _unsqueeze(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    axes = _axes_arg(ins, a)
    out_rank = x.ndim + len(axes)
    return _ap("ExpandDims", x, axis=tuple(sorted(int(v) % out_rank for v in axes)))


@_k("Squeeze")
def _squeeze(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    axes = _axes_arg(ins, a)
    return _ap("Squeeze", x, axis=None if axes is None else tuple(int(v) % x.ndim for v in axes))


@_k("Concat")
def _concat(c: _Ctx, ins: list, a: dict) -> Any:
    xs = [x for x in ins if x is not None]
    return _ap("Concatenate", *xs, axis=int(a["axis"]) % xs[0].ndim)


@_k("Split")
def _split(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    axis = int(a.get("axis", 0)) % x.ndim
    n_out = len(c.node.outputs)
    if len(ins) > 1 and ins[1] is not None:
        sizes = _ints(ins[1])
    elif "split" in a:
        sizes = list(a["split"])
    else:
        n = int(a.get("num_outputs", n_out))
        chunk = -(-x.shape[axis] // n)
        sizes = [min(chunk, x.shape[axis] - i * chunk) for i in range(n)]
    outs, start = [], 0
    for s in sizes:
        outs.append(x[(slice(None),) * axis + (slice(start, start + s),)])
        start += s
    return outs


@_k("Slice")
def _slice(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    if len(ins) > 1:
        starts, ends = _ints(ins[1]), _ints(ins[2])
        axes = _ints(ins[3]) if len(ins) > 3 and ins[3] is not None else list(range(len(starts)))
        steps = _ints(ins[4]) if len(ins) > 4 and ins[4] is not None else [1] * len(starts)
    else:  # opset < 10
        starts, ends = list(a["starts"]), list(a["ends"])
        axes = list(a.get("axes", range(len(starts))))
        steps = [1] * len(starts)
    index: list[Any] = [slice(None)] * x.ndim
    for s, e, ax, st in zip(starts, ends, axes, steps):
        index[int(ax) % x.ndim] = slice(int(s), int(e), int(st))
    return x[tuple(index)]


@_k("Gather")
def _gather(c: _Ctx, ins: list, a: dict) -> Any:
    x, idx = ins
    axis = int(a.get("axis", 0)) % x.ndim
    if idx.dtype.kind not in "iu":
        raise OnnxImportError("Gather: indices must be integers")
    index = idx if idx.ndim else int(_np(idx))
    return x[(slice(None),) * axis + (index,)]


@_k("Compress")
def _compress(c: _Ctx, ins: list, a: dict) -> Any:
    x, cond = ins
    if "axis" not in a:
        x = _ap("Reshape", x, shape=(-1,))
    axis = int(a.get("axis", 0)) % x.ndim
    # the output size depends on the data: evaluated eagerly (cannot be traced with dynamic sizes)
    idx = np.flatnonzero(_np(cond).astype(bool)).astype(np.int64)
    return x[(slice(None),) * axis + (idx,)]


@_k("GatherElements")
def _gather_elements(c: _Ctx, ins: list, a: dict) -> Any:
    x, idx = ins
    axis = int(a.get("axis", 0)) % x.ndim
    n = x.shape[axis]
    idx = _ap("Where", _ap("Less", idx, _t(np.zeros((), idx.dtype))), _ap("Add", idx, _t(np.asarray(n, idx.dtype))),
              idx)
    return _ap("TakeAlongAxis", x, idx, axis=axis)


@_k("GatherND")
def _gather_nd(c: _Ctx, ins: list, a: dict) -> Any:
    x, idx = ins
    if a.get("batch_dims", 0):
        raise OnnxImportError("GatherND: batch_dims > 0 is not supported")
    k = idx.shape[-1]
    parts = tuple(idx[(Ellipsis, i)] for i in range(k))
    return x[parts]


@_k("Expand")
def _expand(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    target = tuple(int(v) for v in np.broadcast_shapes(tuple(x.shape), tuple(_ints(ins[1]))))
    if target == tuple(x.shape):
        return x
    return _ap("BroadcastTo", x, shape=target)


@_k("Tile")
def _tile(c: _Ctx, ins: list, a: dict) -> Any:
    return _ap("Tile", ins[0], reps=tuple(_ints(ins[1])))


@_k("Pad")
def _pad(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    mode = a.get("mode", "constant")
    if mode != "constant":
        raise OnnxImportError(f"Pad: mode {mode!r} is not supported (only 'constant')")
    if len(ins) > 1:
        pads = _ints(ins[1])
        value = _np(ins[2]).item() if len(ins) > 2 and ins[2] is not None else 0
        axes = _ints(ins[3]) if len(ins) > 3 and ins[3] is not None else list(range(x.ndim))
    else:  # opset < 11
        pads, value, axes = list(a["pads"]), a.get("value", 0.0), list(range(x.ndim))
    width = [(0, 0)] * x.ndim
    k = len(axes)
    for i, ax in enumerate(axes):
        width[int(ax) % x.ndim] = (int(pads[i]), int(pads[k + i]))
    if any(b < 0 or e < 0 for b, e in width):
        raise OnnxImportError("Pad: negative pads (cropping) are not supported")
    return _ap("Pad", x, pad_width=tuple(width), value=value)


@_k("Trilu")
def _trilu(c: _Ctx, ins: list, a: dict) -> Any:
    k = _ints(ins[1])[0] if len(ins) > 1 and ins[1] is not None else 0
    return _ap("Triu" if a.get("upper", 1) else "Tril", ins[0], k=k)


# --------------------------------------------------------------------------- #
# constants / creation
# --------------------------------------------------------------------------- #
@_k("Constant")
def _constant(c: _Ctx, ins: list, a: dict) -> Any:
    if "value" in a:
        return np.asarray(a["value"])
    if "value_float" in a:
        return np.asarray(a["value_float"], dtype=np.float32)
    if "value_floats" in a:
        return np.asarray(a["value_floats"], dtype=np.float32)
    if "value_int" in a:
        return np.asarray(a["value_int"], dtype=np.int64)
    if "value_ints" in a:
        return np.asarray(a["value_ints"], dtype=np.int64)
    raise OnnxImportError(f"Constant node {c.node.name!r}: unsupported value attribute {sorted(a)}")


@_k("ConstantOfShape")
def _constant_of_shape(c: _Ctx, ins: list, a: dict) -> Any:
    value = np.asarray(a.get("value", np.zeros(1, dtype=np.float32))).reshape(-1)
    return _ap("Full", shape=tuple(_ints(ins[0])), fill_value=value[0].item(), dtype=value.dtype)


@_k("Range")
def _range(c: _Ctx, ins: list, a: dict) -> Any:
    start, limit, delta = (_np(v) for v in ins)
    dt = start.dtype
    vals = [v.item() for v in (start, limit, delta)]
    # integral bounds are passed as ints so that export can express them in terms of dynamic dimensions
    vals = [int(v) if float(v).is_integer() else v for v in vals]
    return _ap("Arange", start=vals[0], stop=vals[1], step=vals[2], dtype=dt)


@_k("EyeLike")
def _eye_like(c: _Ctx, ins: list, a: dict) -> Any:
    x = ins[0]
    dt = ONNX_TO_NP.get(a["dtype"]) if "dtype" in a else x.dtype
    return _ap("Eye", n=x.shape[0], m=x.shape[1], k=int(a.get("k", 0)), dtype=dt)


@_k("Dropout")
def _dropout(c: _Ctx, ins: list, a: dict) -> Any:
    if c.n_outputs > 1:
        raise OnnxImportError("Dropout: the mask output is not supported")
    if len(ins) > 2 and ins[2] is not None and _np(ins[2]).any():
        raise OnnxImportError("Dropout: only inference mode is supported")
    return ins[0]  # inference: identity


# --------------------------------------------------------------------------- #
# quantization
# --------------------------------------------------------------------------- #
def _per_axis(v: Tensor, rank: int, axis: int) -> Tensor:
    if v.ndim > 1:
        raise OnnxImportError("blocked quantization (a scale per block) is not supported")
    if v.ndim == 0 or rank == 0:
        return v
    shape = [1] * rank
    shape[axis] = -1
    return _ap("Reshape", v, shape=tuple(shape))


@_k("DequantizeLinear")
def _dequantize_linear(c: _Ctx, ins: list, a: dict) -> Any:
    q, scale = ins[0], ins[1]
    zp = ins[2] if len(ins) > 2 else None
    axis = int(a.get("axis", 1)) % max(q.ndim, 1)
    s = _per_axis(scale, q.ndim, axis)
    if zp is None or not np.any(_np(zp)):
        return _ap("Dequantize", q, s)
    centered = _ap("Sub", _cast_to(q, np.dtype(np.int32)), _per_axis(_cast_to(zp, np.dtype(np.int32)), q.ndim, axis))
    return _ap("Mul", _cast_to(centered, scale.dtype), s)


@_k("QuantizeLinear")
def _quantize_linear(c: _Ctx, ins: list, a: dict) -> Any:
    x, scale = ins[0], ins[1]
    zp = ins[2] if len(ins) > 2 and ins[2] is not None else _t(np.zeros((), np.uint8))
    axis = int(a.get("axis", 1)) % max(x.ndim, 1)
    info = np.iinfo(zp.dtype)
    y = _ap("Round", _ap("Div", x, _per_axis(scale, x.ndim, axis)), decimals=0)
    y = _ap("Add", y, _cast_to(_per_axis(zp, x.ndim, axis), x.dtype))
    return _cast_to(_ap("Clip", y, min=float(info.min), max=float(info.max)), zp.dtype)


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
# ops that run eagerly in NumPy when all their inputs are static
_SHAPE_SOURCES = {"Shape", "Size"}
# ops whose static evaluation would turn a shape-dependent result into a data constant
_DATA_FROM_SHAPE = {"ConstantOfShape", "Range", "EyeLike"}
# ops that must stay in the graph even with constant inputs (keeps int8 weights compressed)
_NEVER_STATIC = {"DequantizeLinear"}


def _sanitize(name: str, taken: set[str]) -> str:
    key = re.sub(r"[^0-9a-zA-Z_]", "_", name) or "w"
    if key[0].isdigit():
        key = "w_" + key
    base, i = key, 1
    while key in taken:
        key = f"{base}_{i}"
        i += 1
    taken.add(key)
    return key


class _InputSpec:
    __slots__ = ("name", "dtype", "shape")

    def __init__(self, name: str, dtype: np.dtype, shape: list[Union[int, str, None]]) -> None:
        self.name, self.dtype, self.shape = name, dtype, shape

    def __repr__(self) -> str:
        dims = ", ".join("?" if s is None else str(s) for s in self.shape)
        return f"{self.name}: {self.dtype.name}[{dims}]"


def _spec(vi: dict) -> _InputSpec:
    tt = vi.get("type", {}).get("tensor_type")
    if tt is None:
        raise OnnxImportError(f"graph input/output {vi.get('name')!r} is not a tensor")
    elem = tt.get("elem_type", 1)
    dtype = np.dtype(np.float32) if elem == 16 else ONNX_TO_NP.get(elem)
    if dtype is None:
        raise OnnxImportError(f"graph value {vi.get('name')!r} has unsupported element type {elem}")
    shape: list[Union[int, str, None]] = []
    for d in tt.get("shape", {}).get("dim", []):
        if "dim_value" in d:
            shape.append(int(d["dim_value"]))
        elif d.get("dim_param"):
            shape.append(d["dim_param"])
        else:
            shape.append(None)
    return _InputSpec(vi["name"], dtype, shape)


class OnnxModel(Module):
    """An ONNX graph evaluated with Axyvora primitives (differentiable, trainable).

    Floating-point initializers are ``Parameter``s in :attr:`weights`; int8/uint8
    initializers (quantized weights) are buffers; other integer initializers are
    treated as static constants.  Call it with positional or keyword inputs; a
    single-output model returns a tensor, otherwise a tuple.
    """

    def __init__(self, model: dict, base_dir: str = "") -> None:
        super().__init__()
        graph = model.get("graph")
        if graph is None:
            raise OnnxImportError("the file does not contain an ONNX graph")
        self.opset = 1
        for imp in model.get("opset_import", []):
            if imp.get("domain", "") in ("", "ai.onnx"):
                self.opset = int(imp.get("version", 1))
        self.producer = f"{model.get('producer_name', '')} {model.get('producer_version', '')}".strip()
        self.metadata = {e["key"]: e.get("value", "") for e in model.get("metadata_props", [])}
        self.nodes = [_Node(n, base_dir) for n in graph.get("node", [])]
        missing = sorted({n.op for n in self.nodes if n.op not in _KERNELS})
        if missing:
            raise OnnxImportError(f"unsupported ONNX operators: {', '.join(missing)}")

        self.weights = ParameterDict()
        self._static: dict[str, np.ndarray] = {}
        self._weight_keys: dict[str, str] = {}
        self._buffer_keys: dict[str, str] = {}
        taken: set[str] = set()
        init_names = set()
        for t in graph.get("initializer", []):
            name = t.get("name", "")
            init_names.add(name)
            arr = tensor_to_numpy(t, base_dir)
            if arr.dtype.kind in "fc":
                key = _sanitize(name, taken)
                self.weights[key] = Parameter(np.array(arr))
                self._weight_keys[name] = key
            elif arr.dtype in (np.int8, np.uint8):
                key = _sanitize(name, taken)
                self.register_buffer(f"q_{key}", _make(np.array(arr)))
                self._buffer_keys[name] = f"q_{key}"
            else:
                self._static[name] = np.array(arr)
        self.inputs = [_spec(vi) for vi in graph.get("input", []) if vi.get("name") not in init_names]
        self.outputs = [_spec(vi) for vi in graph.get("output", [])]

    @property
    def input_names(self) -> list[str]:
        return [s.name for s in self.inputs]

    @property
    def output_names(self) -> list[str]:
        return [s.name for s in self.outputs]

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            if args:
                raise TypeError("pass inputs either positionally or by name, not both")
            missing = [n for n in self.input_names if n not in kwargs]
            if missing:
                raise TypeError(f"missing inputs: {missing}")
            args = tuple(kwargs[n] for n in self.input_names)
        if len(args) != len(self.inputs):
            raise TypeError(f"expected {len(self.inputs)} inputs ({self.input_names}), got {len(args)}")
        env: dict[str, Any] = dict(self._static)
        for name, key in self._weight_keys.items():
            env[name] = self.weights[key]
        for name, key in self._buffer_keys.items():
            env[name] = getattr(self, key)
        for spec, v in zip(self.inputs, args):
            t = v if isinstance(v, Tensor) else _make(np.asarray(v))
            if t.dtype != spec.dtype and t.dtype.kind in "biuf":
                t = _cast_to(t, spec.dtype)
            env[spec.name] = t
        derived: set[str] = set()
        for node in self.nodes:
            env.update(self._run_node(node, env, derived))
        outs = []
        for spec in self.outputs:
            v = env[spec.name]
            outs.append(v if isinstance(v, Tensor) else _make(np.asarray(v)))
        return outs[0] if len(outs) == 1 else tuple(outs)

    def _run_node(self, node: _Node, env: dict, derived: set[str]) -> dict:
        try:
            ins = [env[n] if n else None for n in node.inputs]
        except KeyError as e:
            raise OnnxImportError(f"node {node.name!r} reads undefined value {e.args[0]!r}") from None
        while ins and ins[-1] is None:
            ins.pop()
        ctx = _Ctx(node, self.opset)
        kernel = _KERNELS[node.op]
        is_static = all(v is None or isinstance(v, np.ndarray) for v in ins)
        from_shape = any(n in derived for n in node.inputs if n)
        try:
            if node.op in _SHAPE_SOURCES:
                res = kernel(ctx, [_t(v) if v is not None else None for v in ins], node.attrs)
                static_out = True
            elif is_static and node.op not in _NEVER_STATIC and not (from_shape and node.op in _DATA_FROM_SHAPE):
                with trace_scope(None), no_grad():
                    res = kernel(ctx, [_t(v) if v is not None else None for v in ins], node.attrs)
                static_out = True
            else:
                res = kernel(ctx, [_t(v) if v is not None else None for v in ins], node.attrs)
                static_out = False
        except OnnxImportError:
            raise
        except Exception as e:
            raise type(e)(f"while evaluating ONNX node {node.name!r} ({node.op}): {e}") from e
        outs = res if isinstance(res, (list, tuple)) else [res]
        result = {}
        for name, v in zip(node.outputs, outs):
            if not name:
                continue
            if static_out:
                v = v.data if isinstance(v, Tensor) else np.asarray(v)
                if from_shape or node.op in _SHAPE_SOURCES:
                    derived.add(name)
            result[name] = v
        return result

    def extra_repr(self) -> str:
        ins = ", ".join(repr(s) for s in self.inputs)
        outs = ", ".join(repr(s) for s in self.outputs)
        return f"inputs=[{ins}], outputs=[{outs}], nodes={len(self.nodes)}, opset={self.opset}"


def load(source: Union[str, bytes, os.PathLike]) -> OnnxModel:
    """Import an ONNX model (path or bytes) as a differentiable :class:`OnnxModel` module.

    A damaged or malformed file raises ``ValueError``; a valid model that uses something Axyvora
    does not support raises :class:`OnnxImportError`.
    """
    where = base_dir = ""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        path = os.fspath(source)
        where, base_dir = f"{path}: ", os.path.dirname(os.path.abspath(path))
        with open(path, "rb") as f:
            data = f.read()
    try:
        model = decode("ModelProto", data)
    except (ValueError, RecursionError) as e:
        raise ValueError(f"{where}not a valid ONNX file, or a damaged one ({e})") from e
    try:
        return OnnxModel(model, base_dir)
    except KeyError as e:
        raise ValueError(f"{where}malformed ONNX model: a message has no field {e}") from e


def load_program(source: Union[str, bytes, os.PathLike], dim_sizes: Optional[dict[str, int]] = None) -> Any:
    """Import an ONNX model as an :class:`~axyvora.deploy.ExportedProgram` (e.g. to save it as ``.axm``).

    The model is traced into an Axyvora graph.  Named (``dim_param``) and unknown
    dimensions of the inputs stay dynamic; ``dim_sizes`` sets the sizes used for
    tracing (default 2), which matters only for models that need a particular
    size (e.g. a minimum sequence length).
    """
    from ..deploy import export as ax_export

    module = load(source)
    dim_sizes = dict(dim_sizes or {})
    rng = np.random.default_rng(0)
    examples, dyn = [], {}
    for i, spec in enumerate(module.inputs):
        shape = []
        for axis, s in enumerate(spec.shape):
            if isinstance(s, int) and s > 0:
                shape.append(s)
                continue
            name = s if isinstance(s, str) else f"{spec.name}_dim{axis}"
            dyn.setdefault(i, {})[axis] = name
            shape.append(int(dim_sizes.get(name, 2)))
        if spec.dtype.kind == "f":
            examples.append(rng.standard_normal(shape).astype(spec.dtype))
        else:
            examples.append(np.zeros(shape, dtype=spec.dtype))
    metadata = dict(module.metadata)
    metadata.setdefault("source_format", "onnx")
    if module.producer:
        metadata.setdefault("onnx_producer", module.producer)
    return ax_export(module, tuple(examples), input_names=module.input_names, output_names=module.output_names,
                     dynamic_axes=dyn or None, metadata=metadata)


def load_session(source: Union[str, bytes, os.PathLike], dim_sizes: Optional[dict[str, int]] = None,
                 precompute: bool = True) -> Any:
    """Import an ONNX model as an :class:`~axyvora.deploy.InferenceSession` (see :func:`load_program`)."""
    from ..deploy import InferenceSession

    return InferenceSession(load_program(source, dim_sizes), precompute=precompute)
