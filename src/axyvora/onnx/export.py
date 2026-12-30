"""Translate Axyvora graphs (``ExportedProgram``) to ONNX.

The exporter works on the same optimised graph that ``ax.export`` writes to
``.axm`` files: every node is one Axyvora primitive, which is lowered to one or
more ONNX operators (opset 17).  Shape-dependent attributes that were inferred
as polynomials of dynamic dimensions (``Sym``) are computed at run time from
``Shape`` ops, so dynamic batch / sequence dimensions survive the conversion.

Dtypes follow NumPy's promotion rules exactly: the exporter first runs the
graph once on probe inputs to record the dtype and rank of every value, then
inserts ``Cast`` nodes wherever ONNX would otherwise disagree with NumPy (ONNX
operators never promote implicitly).
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from .._version import __version__
from ..jit.graph import Sym, has_sym
from ..serialization import FILE_MODE
from ._proto import NP_TO_ONNX, AttrType, encode, tensor_proto

__all__ = ["export", "to_model_proto", "register_op", "OnnxExportError", "OPSET", "IR_VERSION",
           "supported_ops"]

OPSET = 17
IR_VERSION = 8
INT64_MAX = (1 << 63) - 1
INT64_MIN = -(1 << 63)
_PROTO_LIMIT = (1 << 31) - 1


class OnnxExportError(RuntimeError):
    """The graph contains something that cannot be expressed in ONNX."""


# --------------------------------------------------------------------------- #
# graph builder
# --------------------------------------------------------------------------- #
def _attr(name: str, value: Any) -> dict:
    if isinstance(value, bool):
        return {"name": name, "type": AttrType.INT, "i": int(value)}
    if isinstance(value, (int, np.integer)):
        return {"name": name, "type": AttrType.INT, "i": int(value)}
    if isinstance(value, (float, np.floating)):
        return {"name": name, "type": AttrType.FLOAT, "f": float(value)}
    if isinstance(value, str):
        return {"name": name, "type": AttrType.STRING, "s": value.encode("utf-8")}
    if isinstance(value, np.ndarray):
        return {"name": name, "type": AttrType.TENSOR, "t": tensor_proto("", value)}
    if isinstance(value, (list, tuple)):
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in value):
            return {"name": name, "type": AttrType.INTS, "ints": [int(v) for v in value]}
        return {"name": name, "type": AttrType.FLOATS, "floats": [float(v) for v in value]}
    raise TypeError(f"cannot encode ONNX attribute {name}={value!r}")


class _Builder:
    """Accumulates ONNX nodes and initializers; hands out unique value names."""

    def __init__(self, dim_sources: dict[str, tuple[str, int]]) -> None:
        self.nodes: list[dict] = []
        self.initializers: dict[str, np.ndarray] = {}
        self.dim_sources = dim_sources  # dynamic dim name -> (graph input name, axis)
        self._n = 0
        self._const_cache: dict[tuple, str] = {}
        self._sym_cache: dict[Any, str] = {}
        self.reserved: set[str] = set()
        self.scope = ""  # module path of the Axyvora node being lowered (used in ONNX node names)
        self.domains: dict[str, int] = {}  # custom operator domains used -> opset version

    def fresh(self, hint: str = "t") -> str:
        while True:
            self._n += 1
            name = f"_{hint}{self._n}"
            if name not in self.reserved:
                return name

    def node(self, op: str, inputs: Sequence[str], n_out: int = 1, domain: Optional[str] = None,
             domain_version: int = 1, **attrs: Any) -> Any:
        """Emit one node. ``domain`` puts it in a custom operator domain (declared in ``opset_import``)."""
        outs = [self.fresh(op.lower()) for _ in range(n_out)]
        name = f"/{self.scope.replace('.', '/')}/{op}_{len(self.nodes)}" if self.scope else f"{op}_{len(self.nodes)}"
        node = {"op_type": op, "input": list(inputs), "output": outs, "name": name,
                "attribute": [_attr(k, v) for k, v in attrs.items() if v is not None]}
        if domain:
            node["domain"] = domain
            self.domains[domain] = max(self.domains.get(domain, 1), int(domain_version))
        self.nodes.append(node)
        return outs[0] if n_out == 1 else outs

    def const(self, value: Any, dtype: Any = None) -> str:
        arr = np.asarray(value, dtype=dtype)
        key = (arr.dtype.str, arr.shape, arr.tobytes()) if arr.size <= 64 else None
        if key is not None and key in self._const_cache:
            return self._const_cache[key]
        name = self.fresh("c")
        self.initializers[name] = np.asarray(arr, order="C")
        if key is not None:
            self._const_cache[key] = name
        return name

    def scalar(self, value: Any, dtype: Any) -> str:
        return self.const(np.asarray(value, dtype=dtype))

    def cast(self, name: str, src: np.dtype, dst: np.dtype) -> str:
        if np.dtype(src) == np.dtype(dst):
            return name
        if np.dtype(dst) not in NP_TO_ONNX:
            raise OnnxExportError(f"dtype {dst} has no ONNX equivalent")
        return self.node("Cast", [name], to=NP_TO_ONNX[np.dtype(dst)])

    # -- dynamic dimensions ---------------------------------------------- #
    def dim(self, name: str) -> str:
        """1-D int64 tensor ``[size]`` of a dynamic dimension, read from a graph input's shape."""
        key = ("dim", name)
        if key not in self._sym_cache:
            if name not in self.dim_sources:
                raise OnnxExportError(f"dynamic dimension {name!r} does not appear in any input shape")
            src, axis = self.dim_sources[name]
            self._sym_cache[key] = self.node("Shape", [src], start=axis, end=axis + 1)
        return self._sym_cache[key]

    def sym(self, s: Sym) -> str:
        """1-D int64 tensor ``[value]`` holding the run-time value of ``s``."""
        if s in self._sym_cache:
            return self._sym_cache[s]
        total: Optional[str] = None
        const_part = 0
        for c, names in s.terms:
            if not names:
                const_part += c
                continue
            term = self.dim(names[0])
            for n in names[1:]:
                term = self.node("Mul", [term, self.dim(n)])
            if c != 1:
                term = self.node("Mul", [term, self.const([c], np.int64)])
            total = term if total is None else self.node("Add", [total, term])
        if total is None:
            out = self.const([const_part], np.int64)
        else:
            out = total if const_part == 0 else self.node("Add", [total, self.const([const_part], np.int64)])
        self._sym_cache[s] = out
        return out

    def ints(self, values: Sequence[Any]) -> str:
        """1-D int64 tensor from Python ints and/or ``Sym`` values."""
        values = list(values)
        if not has_sym(values):
            return self.const(np.asarray(values, dtype=np.int64).reshape(-1))
        parts: list[str] = []
        run: list[int] = []
        for v in values:
            if isinstance(v, Sym):
                if run:
                    parts.append(self.const(np.asarray(run, dtype=np.int64)))
                    run = []
                parts.append(self.sym(v))
            else:
                run.append(int(v))
        if run:
            parts.append(self.const(np.asarray(run, dtype=np.int64)))
        return parts[0] if len(parts) == 1 else self.node("Concat", parts, axis=0)

    def int_scalar(self, v: Any) -> str:
        """0-D int64 tensor from an int or ``Sym``."""
        if isinstance(v, Sym):
            return self.node("Squeeze", [self.sym(v), self.const([0], np.int64)])
        return self.const(np.asarray(int(v), dtype=np.int64))

    def shape_slice(self, x: str, start: Optional[int] = None, end: Optional[int] = None) -> str:
        return self.node("Shape", [x], start=start, end=end)


class _N:
    """View of one Axyvora node handed to a translator."""

    __slots__ = ("op", "attrs", "inputs", "in_dtypes", "in_ranks", "in_shapes", "out_dtype", "out_rank",
                 "const_values")

    def __init__(self, op: str, attrs: dict, inputs: list[str], in_dtypes: list[np.dtype], in_ranks: list[int],
                 in_shapes: list[tuple], out_dtype: np.dtype, out_rank: int, const_values: list[Any]) -> None:
        self.op, self.attrs, self.inputs = op, attrs, inputs
        self.in_dtypes, self.in_ranks, self.in_shapes = in_dtypes, in_ranks, in_shapes
        self.out_dtype, self.out_rank, self.const_values = out_dtype, out_rank, const_values


Translator = Callable[[_Builder, _N], str]
_TRANSLATORS: dict[str, Translator] = {}


def register_op(op_name: str) -> Callable[[Translator], Translator]:
    """Register an ONNX lowering for an Axyvora op (including user-defined ``Function`` subclasses).

    The translator receives the graph builder and a node view, emits ONNX nodes
    with ``b.node(...)`` and returns the name of the value holding the result::

        @ax.onnx.register_op("mypkg.ops.Swish")
        def _swish(b, n):
            return b.node("Mul", [n.inputs[0], b.node("Sigmoid", [n.inputs[0]])])
    """

    def deco(fn: Translator) -> Translator:
        _TRANSLATORS[op_name] = fn
        return fn

    return deco


def supported_ops() -> list[str]:
    """Names of the Axyvora ops the ONNX exporter can translate."""
    return sorted(_TRANSLATORS)


# --------------------------------------------------------------------------- #
# helpers used by translators
# --------------------------------------------------------------------------- #
def _cast_inputs(b: _Builder, n: _N, dtype: np.dtype, which: Optional[Sequence[int]] = None) -> list[str]:
    idx = range(len(n.inputs)) if which is None else which
    out = list(n.inputs)
    for i in idx:
        out[i] = b.cast(n.inputs[i], n.in_dtypes[i], dtype)
    return out


def _axes_list(axis: Any, rank: int) -> Optional[list[int]]:
    if axis is None:
        return None
    if isinstance(axis, (int, np.integer)):
        axis = (axis,)
    return [int(a) % max(rank, 1) for a in axis]


def _require_static(n: _N, *names: str) -> None:
    for k in names:
        if has_sym(n.attrs.get(k)):
            raise OnnxExportError(f"{n.op}: attribute {k!r} depends on a dynamic dimension, which ONNX "
                                  f"requires to be static; export with that dimension static")


# -- element-wise ----------------------------------------------------------- #
_UNARY = {
    "Abs": "Abs", "Neg": "Neg", "Exp": "Exp", "Log": "Log", "Sqrt": "Sqrt", "Reciprocal": "Reciprocal",
    "Sin": "Sin", "Cos": "Cos", "Tan": "Tan", "Tanh": "Tanh", "Sigmoid": "Sigmoid", "Relu": "Relu",
    "Floor": "Floor", "Ceil": "Ceil", "Sign": "Sign", "Erf": "Erf", "Arctan": "Atan",
    "Identity": "Identity", "Copy": "Identity", "StopGradient": "Identity", "ToDevice": "Identity",
}


def _unary(onnx_op: str) -> Translator:
    def tr(b: _Builder, n: _N) -> str:
        (x,) = _cast_inputs(b, n, n.out_dtype, [0])[:1]
        return b.node(onnx_op, [x])

    return tr


for _op, _onnx in _UNARY.items():
    _TRANSLATORS[_op] = _unary(_onnx)

_BINARY = {"Add": "Add", "Sub": "Sub", "Mul": "Mul", "Div": "Div", "Maximum": "Max", "Minimum": "Min",
           "MatMul": "MatMul"}


def _binary(onnx_op: str) -> Translator:
    def tr(b: _Builder, n: _N) -> str:
        return b.node(onnx_op, _cast_inputs(b, n, n.out_dtype))

    return tr


for _op, _onnx in _BINARY.items():
    _TRANSLATORS[_op] = _binary(_onnx)

_COMPARE = {"Equal": "Equal", "Greater": "Greater", "GreaterEqual": "GreaterOrEqual", "Less": "Less",
            "LessEqual": "LessOrEqual"}


def _compare(onnx_op: str) -> Translator:
    def tr(b: _Builder, n: _N) -> str:
        common = np.result_type(*n.in_dtypes)
        ins = _cast_inputs(b, n, common)
        if common == np.bool_ and onnx_op != "Equal":
            ins = [b.cast(i, np.bool_, np.int32) for i in ins]
        return b.node(onnx_op, ins)

    return tr


for _op, _onnx in _COMPARE.items():
    _TRANSLATORS[_op] = _compare(_onnx)


@register_op("NotEqual")
def _not_equal(b: _Builder, n: _N) -> str:
    return b.node("Not", [_compare("Equal")(b, n)])


def _logical(onnx_op: str) -> Translator:
    def tr(b: _Builder, n: _N) -> str:
        return b.node(onnx_op, _cast_inputs(b, n, np.dtype(np.bool_)))

    return tr


for _op, _onnx in {"LogicalAnd": "And", "LogicalOr": "Or", "LogicalXor": "Xor", "LogicalNot": "Not"}.items():
    _TRANSLATORS[_op] = _logical(_onnx)


@register_op("Pow")
def _pow(b: _Builder, n: _N) -> str:
    return b.node("Pow", _cast_inputs(b, n, n.out_dtype))


@register_op("PowScalar")
def _pow_scalar(b: _Builder, n: _N) -> str:
    x = b.cast(n.inputs[0], n.in_dtypes[0], n.out_dtype)
    e = n.attrs["exponent"]
    if e == 2:
        return b.node("Mul", [x, x])
    if e == 1:
        return b.node("Identity", [x])
    if e == -1 and n.out_dtype.kind == "f":
        return b.node("Reciprocal", [x])
    if e == 0.5 and n.out_dtype.kind == "f":
        return b.node("Sqrt", [x])
    return b.node("Pow", [x, b.scalar(e, n.out_dtype)])


@register_op("Remainder")
def _remainder(b: _Builder, n: _N) -> str:
    a, c = _cast_inputs(b, n, n.out_dtype)
    if n.out_dtype.kind in "iu":
        return b.node("Mod", [a, c], fmod=0)  # Python/NumPy semantics for integers
    # floats: a - floor(a / c) * c  (sign follows the divisor, like NumPy)
    return b.node("Sub", [a, b.node("Mul", [b.node("Floor", [b.node("Div", [a, c])]), c])])


@register_op("FloorDivide")
def _floor_divide(b: _Builder, n: _N) -> str:
    a, c = _cast_inputs(b, n, n.out_dtype)
    if n.out_dtype.kind in "iu":
        # exact: (a - (a mod c)) / c, with Python-style mod
        return b.node("Div", [b.node("Sub", [a, b.node("Mod", [a, c], fmod=0)]), c])
    return b.node("Floor", [b.node("Div", [a, c])])


@register_op("Where")
def _where(b: _Builder, n: _N) -> str:
    cond = b.cast(n.inputs[0], n.in_dtypes[0], np.dtype(np.bool_))
    a = b.cast(n.inputs[1], n.in_dtypes[1], n.out_dtype)
    c = b.cast(n.inputs[2], n.in_dtypes[2], n.out_dtype)
    return b.node("Where", [cond, a, c])


@register_op("Clip")
def _clip(b: _Builder, n: _N) -> str:
    x = b.cast(n.inputs[0], n.in_dtypes[0], n.out_dtype)
    lo, hi = n.attrs.get("min"), n.attrs.get("max")
    ins = [x, b.scalar(lo, n.out_dtype) if lo is not None else "", b.scalar(hi, n.out_dtype) if hi is not None else ""]
    while ins[-1] == "":
        ins.pop()
    return b.node("Clip", ins)


@register_op("Cast")
@register_op("CastNoGrad")
def _cast(b: _Builder, n: _N) -> str:
    out = b.cast(n.inputs[0], n.in_dtypes[0], n.out_dtype)
    return out if out != n.inputs[0] else b.node("Identity", [out])


@register_op("LeakyRelu")
def _leaky_relu(b: _Builder, n: _N) -> str:
    return b.node("LeakyRelu", [n.inputs[0]], alpha=float(n.attrs["negative_slope"]))


@register_op("Elu")
def _elu(b: _Builder, n: _N) -> str:
    return b.node("Elu", [n.inputs[0]], alpha=float(n.attrs["alpha"]))


@register_op("Silu")
def _silu(b: _Builder, n: _N) -> str:
    x = n.inputs[0]
    return b.node("Mul", [x, b.node("Sigmoid", [x])])


@register_op("Gelu")
def _gelu(b: _Builder, n: _N) -> str:
    x, dt = n.inputs[0], n.out_dtype
    half = b.node("Mul", [x, b.scalar(0.5, dt)])
    if n.attrs.get("approximate", "none") == "tanh":
        x3 = b.node("Mul", [b.node("Mul", [x, x]), x])
        inner = b.node("Add", [x, b.node("Mul", [x3, b.scalar(0.044715, dt)])])
        t = b.node("Tanh", [b.node("Mul", [inner, b.scalar(np.sqrt(2.0 / np.pi), dt)])])
    else:
        t = b.node("Erf", [b.node("Mul", [x, b.scalar(1.0 / np.sqrt(2.0), dt)])])
    return b.node("Mul", [half, b.node("Add", [t, b.scalar(1.0, dt)])])


@register_op("Softplus")
def _softplus(b: _Builder, n: _N) -> str:
    x, dt = n.inputs[0], n.out_dtype
    beta, threshold = float(n.attrs["beta"]), float(n.attrs["threshold"])
    bx = x if beta == 1.0 else b.node("Mul", [x, b.scalar(beta, dt)])
    soft = b.node("Softplus", [bx])
    if beta != 1.0:
        soft = b.node("Div", [soft, b.scalar(beta, dt)])
    return b.node("Where", [b.node("Greater", [bx, b.scalar(threshold, dt)]), x, soft])


@register_op("LogSigmoid")
def _log_sigmoid(b: _Builder, n: _N) -> str:
    return b.node("Neg", [b.node("Softplus", [b.node("Neg", [n.inputs[0]])])])


@register_op("Expm1")
def _expm1(b: _Builder, n: _N) -> str:
    return b.node("Sub", [b.node("Exp", [n.inputs[0]]), b.scalar(1.0, n.out_dtype)])


@register_op("Log1p")
def _log1p(b: _Builder, n: _N) -> str:
    return b.node("Log", [b.node("Add", [n.inputs[0], b.scalar(1.0, n.out_dtype)])])


@register_op("Round")
def _round(b: _Builder, n: _N) -> str:
    x, dec = n.inputs[0], int(n.attrs.get("decimals", 0))
    if n.out_dtype.kind != "f":
        return b.node("Identity", [x])
    if dec == 0:
        return b.node("Round", [x])
    s = b.scalar(10.0 ** dec, n.out_dtype)
    return b.node("Div", [b.node("Round", [b.node("Mul", [x, s])]), s])


def _float_view(b: _Builder, n: _N) -> tuple[str, np.dtype]:
    dt = n.in_dtypes[0]
    if dt.kind == "f":
        return n.inputs[0], dt
    return b.cast(n.inputs[0], dt, np.dtype(np.float32)), np.dtype(np.float32)


@register_op("IsNan")
def _isnan(b: _Builder, n: _N) -> str:
    return b.node("IsNaN", [_float_view(b, n)[0]])


@register_op("IsInf")
def _isinf(b: _Builder, n: _N) -> str:
    return b.node("IsInf", [_float_view(b, n)[0]])


@register_op("IsFinite")
def _isfinite(b: _Builder, n: _N) -> str:
    x = _float_view(b, n)[0]
    return b.node("Not", [b.node("Or", [b.node("IsNaN", [x]), b.node("IsInf", [x])])])


@register_op("NanToNum")
def _nan_to_num(b: _Builder, n: _N) -> str:
    x, dt = n.inputs[0], n.out_dtype
    if dt.kind != "f":
        return b.node("Identity", [x])
    fi = np.finfo(dt)
    nan, pinf, ninf = n.attrs.get("nan"), n.attrs.get("posinf"), n.attrs.get("neginf")
    nan = 0.0 if nan is None else nan
    pinf = fi.max if pinf is None else pinf
    ninf = fi.min if ninf is None else ninf
    y = b.node("Where", [b.node("IsNaN", [x]), b.scalar(nan, dt), x])
    y = b.node("Where", [b.node("IsInf", [x], detect_negative=0), b.scalar(pinf, dt), y])
    return b.node("Where", [b.node("IsInf", [x], detect_positive=0), b.scalar(ninf, dt), y])


# -- softmax / reductions ------------------------------------------------- #
@register_op("Softmax")
def _softmax(b: _Builder, n: _N) -> str:
    return b.node("Softmax", [n.inputs[0]], axis=int(n.attrs["axis"]))


@register_op("LogSoftmax")
def _log_softmax(b: _Builder, n: _N) -> str:
    return b.node("LogSoftmax", [n.inputs[0]], axis=int(n.attrs["axis"]))


def _reduce(b: _Builder, op: str, x: str, axes: Optional[list[int]], keepdims: bool) -> str:
    if op == "ReduceSum":  # opset >= 13: axes is an input
        ins = [x] if axes is None else [x, b.const(np.asarray(axes, dtype=np.int64))]
        return b.node(op, ins, keepdims=int(keepdims))
    return b.node(op, [x], axes=axes, keepdims=int(keepdims))


def _reduction(onnx_op: str) -> Translator:
    def tr(b: _Builder, n: _N) -> str:
        x = b.cast(n.inputs[0], n.in_dtypes[0], n.out_dtype)
        axes = _axes_list(n.attrs.get("axis"), n.in_ranks[0])
        return _reduce(b, onnx_op, x, axes, bool(n.attrs.get("keepdims", False)))

    return tr


for _op, _onnx in {"Sum": "ReduceSum", "Mean": "ReduceMean", "Max": "ReduceMax", "Min": "ReduceMin",
                   "Prod": "ReduceProd"}.items():
    _TRANSLATORS[_op] = _reduction(_onnx)


def _bool_reduction(onnx_op: str) -> Translator:
    def tr(b: _Builder, n: _N) -> str:
        x = b.cast(b.cast(n.inputs[0], n.in_dtypes[0], np.dtype(np.bool_)), np.dtype(np.bool_), np.dtype(np.int32))
        axes = _axes_list(n.attrs.get("axis"), n.in_ranks[0])
        r = _reduce(b, onnx_op, x, axes, bool(n.attrs.get("keepdims", False)))
        return b.cast(r, np.dtype(np.int32), np.dtype(np.bool_))

    return tr


_TRANSLATORS["All"] = _bool_reduction("ReduceMin")
_TRANSLATORS["Any"] = _bool_reduction("ReduceMax")


@register_op("Var")
def _var(b: _Builder, n: _N) -> str:
    x = b.cast(n.inputs[0], n.in_dtypes[0], n.out_dtype)
    axes = _axes_list(n.attrs.get("axis"), n.in_ranks[0])
    keep = bool(n.attrs.get("keepdims", False))
    d = b.node("Sub", [x, b.node("ReduceMean", [x], axes=axes, keepdims=1)])
    v = b.node("ReduceMean", [b.node("Mul", [d, d])], axes=axes, keepdims=int(keep))
    ddof = n.attrs.get("ddof", 0)
    if ddof:
        shape = b.node("Shape", [x])
        dims = shape if axes is None else b.node("Gather", [shape, b.const(np.asarray(axes, dtype=np.int64))])
        cnt = b.cast(b.node("ReduceProd", [dims], keepdims=0), np.dtype(np.int64), n.out_dtype)
        v = b.node("Mul", [v, b.node("Div", [cnt, b.node("Sub", [cnt, b.scalar(ddof, n.out_dtype)])])])
    return v


@register_op("LogSumExp")
def _logsumexp(b: _Builder, n: _N) -> str:
    x, dt = b.cast(n.inputs[0], n.in_dtypes[0], n.out_dtype), n.out_dtype
    axes = _axes_list(n.attrs.get("axis"), n.in_ranks[0])
    m = b.node("ReduceMax", [x], axes=axes, keepdims=1)
    m = b.node("Where", [b.node("IsInf", [m]), b.scalar(0.0, dt), m])
    s = _reduce(b, "ReduceSum", b.node("Exp", [b.node("Sub", [x, m])]), axes, True)
    out = b.node("Add", [b.node("Log", [s]), m])
    if not n.attrs.get("keepdims", False):
        out = b.node("Squeeze", [out] + ([b.const(np.asarray(axes, dtype=np.int64))] if axes is not None else []))
    return out


def _arg(onnx_op: str) -> Translator:
    def tr(b: _Builder, n: _N) -> str:
        x, axis, keep = n.inputs[0], n.attrs.get("axis"), bool(n.attrs.get("keepdims", False))
        if n.in_dtypes[0] == np.bool_:
            x = b.cast(x, np.dtype(np.bool_), np.dtype(np.int32))
        if axis is None:
            r = b.node(onnx_op, [b.node("Reshape", [x, b.const([-1], np.int64)])], axis=0, keepdims=0)
            if keep:
                r = b.node("Reshape", [r, b.const([1] * n.in_ranks[0], np.int64)])
        else:
            r = b.node(onnx_op, [x], axis=int(axis), keepdims=int(keep), select_last_index=0)
        return b.cast(r, np.dtype(np.int64), n.out_dtype)

    return tr


_TRANSLATORS["ArgMax"] = _arg("ArgMax")
_TRANSLATORS["ArgMin"] = _arg("ArgMin")


@register_op("ArgSort")
def _argsort(b: _Builder, n: _N) -> str:
    x, axis = n.inputs[0], n.attrs.get("axis", -1)
    if axis is None:
        x, axis = b.node("Reshape", [x, b.const([-1], np.int64)]), 0
    axis = int(axis) % max(n.in_ranks[0], 1)
    k = b.node("Shape", [x], start=axis, end=axis + 1)
    _, idx = b.node("TopK", [x, k], n_out=2, axis=axis, largest=int(bool(n.attrs.get("descending"))), sorted=1)
    return b.cast(idx, np.dtype(np.int64), n.out_dtype)


@register_op("Cumsum")
def _cumsum(b: _Builder, n: _N) -> str:
    x, axis = b.cast(n.inputs[0], n.in_dtypes[0], n.out_dtype), n.attrs.get("axis")
    if axis is None:
        x, axis = b.node("Reshape", [x, b.const([-1], np.int64)]), 0
    return b.node("CumSum", [x, b.const(np.asarray(int(axis), dtype=np.int64))])


# -- linear algebra / nn --------------------------------------------------- #
@register_op("Linear")
def _linear(b: _Builder, n: _N) -> str:
    ins = _cast_inputs(b, n, n.out_dtype)
    x, w = ins[0], ins[1]
    bias = ins[2] if len(ins) > 2 else None
    if n.in_ranks[0] == 2 and n.out_dtype.kind == "f" and (bias is None or n.in_ranks[2] <= 1):
        return b.node("Gemm", [x, w] + ([bias] if bias else []), transB=1)
    const_w = n.const_values[1]
    if const_w is not None:
        wt = b.const(np.ascontiguousarray(const_w.astype(n.out_dtype).T))
    else:
        wt = b.node("Transpose", [w], perm=[1, 0])
    out = b.node("MatMul", [x, wt])
    return b.node("Add", [out, bias]) if bias else out


@register_op("Einsum")
def _einsum(b: _Builder, n: _N) -> str:
    return b.node("Einsum", _cast_inputs(b, n, n.out_dtype), equation=n.attrs["subscripts"].replace(" ", ""))


@register_op("Attention")
def _attention(b: _Builder, n: _N) -> str:
    """Fused attention -> MatMul / Softmax / MatMul (with run-time causal mask and grouped heads)."""
    dt = n.out_dtype
    q, k, v = _cast_inputs(b, n, dt, [0, 1, 2])[:3]
    rq, rk = n.in_ranks[0], n.in_ranks[1]
    grouped = rq >= 3 and rk >= 3 and n.in_shapes[0][-3] != n.in_shapes[1][-3]
    if grouped:
        hk = n.in_shapes[1][-3]
        g = n.in_shapes[0][-3] // hk
        q = b.node("Reshape", [q, _merge_shape(b, q, rq, rq - 3, rq - 2, [hk, g])])
        k = b.node("Unsqueeze", [k, b.const([rk - 2], np.int64)])
        v = b.node("Unsqueeze", [v, b.const([n.in_ranks[2] - 2], np.int64)])
    perm_rank = rk + (1 if grouped else 0)
    kt = b.node("Transpose", [k], perm=list(range(perm_rank - 2)) + [perm_rank - 1, perm_rank - 2])
    scores = b.node("Mul", [b.node("MatMul", [q, kt]), b.scalar(n.attrs["scale"], dt)])
    neg = b.scalar(np.finfo(dt).min, dt)
    if n.attrs.get("causal"):
        lq = b.node("Squeeze", [b.node("Shape", [q], start=-2, end=-1), b.const([0], np.int64)])
        lk = b.node("Squeeze", [b.node("Shape", [k], start=-2, end=-1), b.const([0], np.int64)])
        zero, one = b.const(np.asarray(0, np.int64)), b.const(np.asarray(1, np.int64))
        rows = b.node("Add", [b.node("Range", [zero, lq, one]), b.node("Sub", [lk, lq])])
        cols = b.node("Range", [zero, lk, one])
        allowed = b.node("LessOrEqual", [b.node("Unsqueeze", [cols, b.const([0], np.int64)]),
                                         b.node("Unsqueeze", [rows, b.const([1], np.int64)])])
        scores = b.node("Where", [allowed, scores, neg])
    if len(n.inputs) > 3:
        mask, mdt, mrank = n.inputs[3], n.in_dtypes[3], n.in_ranks[3]
        if grouped and mrank >= 3:
            if n.in_shapes[3][-3] == n.in_shapes[0][-3]:
                mask = b.node("Reshape", [mask, _merge_shape(b, mask, mrank, mrank - 3, mrank - 2, [hk, g])])
            else:
                mask = b.node("Unsqueeze", [mask, b.const([mrank - 2], np.int64)])
        if mdt == np.bool_:
            scores = b.node("Where", [mask, scores, neg])
        else:
            scores = b.node("Add", [scores, b.cast(mask, mdt, dt)])
    out = b.node("MatMul", [b.node("Softmax", [scores], axis=-1), v])
    if grouped:
        out = b.node("Reshape", [out, _merge_shape(b, out, rq + 1, rq - 3, rq - 1, [-1])])
    return out


@register_op("Det")
def _det(b: _Builder, n: _N) -> str:
    return b.node("Det", [n.inputs[0]])


def _pads4(p: Sequence[int]) -> list[int]:
    pt, pb, pl, pr = (int(v) for v in p)
    return [pt, pl, pb, pr]  # ONNX: begins for each spatial axis, then ends


@register_op("Conv2d")
def _conv2d(b: _Builder, n: _N) -> str:
    _require_static(n, "stride", "padding", "dilation", "groups")
    a = n.attrs
    x, w = _cast_inputs(b, n, n.out_dtype)
    return b.node("Conv", [x, w], kernel_shape=list(n.in_shapes[1][2:]), strides=list(a["stride"]),
                  pads=_pads4(a["padding"]), dilations=list(a["dilation"]), group=int(a["groups"]))


@register_op("ConvTranspose2d")
def _conv_transpose2d(b: _Builder, n: _N) -> str:
    _require_static(n, "stride", "padding", "dilation", "groups", "output_padding")
    a = n.attrs
    x, w = _cast_inputs(b, n, n.out_dtype)
    return b.node("ConvTranspose", [x, w], kernel_shape=list(n.in_shapes[1][2:]), strides=list(a["stride"]),
                  pads=_pads4(a["padding"]), dilations=list(a["dilation"]), group=int(a["groups"]),
                  output_padding=list(a["output_padding"]))


@register_op("MaxPool2d")
def _maxpool(b: _Builder, n: _N) -> str:
    _require_static(n, "kernel_size", "stride", "padding")
    a = n.attrs
    return b.node("MaxPool", [n.inputs[0]], kernel_shape=list(a["kernel_size"]), strides=list(a["stride"]),
                  pads=_pads4(a["padding"]))


@register_op("AvgPool2d")
def _avgpool(b: _Builder, n: _N) -> str:
    _require_static(n, "kernel_size", "stride", "padding")
    a = n.attrs
    return b.node("AveragePool", [n.inputs[0]], kernel_shape=list(a["kernel_size"]), strides=list(a["stride"]),
                  pads=_pads4(a["padding"]), count_include_pad=1)


@register_op("Int8Linear")
def _int8_linear(b: _Builder, n: _N) -> str:
    """Integer linear layer -> quantize activations, ``MatMulInteger`` (int8 x int8 -> int32), rescale."""
    x, qw, w_scale = n.inputs[:3]
    qw_val, ws_val = n.const_values[1], n.const_values[2]
    if qw_val is None or ws_val is None:
        raise OnnxExportError("Int8Linear needs constant weights to export")
    rank, k, n_out = n.in_ranks[0], n.in_shapes[1][1], n.in_shapes[1][0]
    x = b.cast(x, n.in_dtypes[0], np.dtype(np.float32))
    x2 = b.node("Reshape", [x, b.const([-1, k], np.int64)])
    act = float(n.attrs.get("act_scale", 0.0))
    if act > 0:
        scale = b.const(np.full((1, 1), act, np.float32))
    else:
        amax = b.node("ReduceMax", [b.node("Abs", [x2])], axes=[1], keepdims=1)
        scale = b.node("Where", [b.node("Greater", [amax, b.scalar(0.0, np.float32)]),
                                 b.node("Div", [amax, b.scalar(127.0, np.float32)]), b.scalar(1.0, np.float32)])
    rounded = b.node("Round", [b.node("Div", [x2, scale])])
    qx = b.cast(b.node("Clip", [rounded, b.scalar(-127.0, np.float32), b.scalar(127.0, np.float32)]),
                np.dtype(np.float32), np.dtype(np.int8))
    acc = b.node("MatMulInteger", [qx, b.const(np.ascontiguousarray(qw_val.T))])
    # per-column weight scale first, per-row activation scale separately: ONNX Runtime's default optimizer
    # fuses MatMulInteger -> Cast -> Mul(scale) and mishandles a per-row scale inside that fusion
    out = b.node("Mul", [b.cast(acc, np.dtype(np.int32), np.dtype(np.float32)),
                         b.const(ws_val.reshape(1, -1).astype(np.float32))])
    out = b.node("Mul", [out, scale])
    if len(n.inputs) > 3:
        out = b.node("Add", [out, b.cast(n.inputs[3], n.in_dtypes[3], np.dtype(np.float32))])
    shape = _merge_shape(b, n.inputs[0], rank, rank - 1, rank, [n_out])
    return b.cast(b.node("Reshape", [out, shape]), np.dtype(np.float32), n.out_dtype)


@register_op("Dequantize")
def _dequantize(b: _Builder, n: _N) -> str:
    q, scale = n.inputs
    sv = n.const_values[1]
    qdt, sdt = n.in_dtypes
    if sv is not None and qdt in (np.int8, np.uint8) and sdt == np.float32 and sv.ndim == n.in_ranks[0]:
        big = [i for i, s in enumerate(sv.shape) if s != 1]
        if len(big) <= 1 and (not big or sv.shape[big[0]] == n.in_shapes[0][big[0]]):
            if big:
                s1 = b.const(np.ascontiguousarray(sv.reshape(-1)))
                zp = b.const(np.zeros(sv.shape[big[0]], dtype=qdt))
                return b.node("DequantizeLinear", [q, s1, zp], axis=big[0])
            return b.node("DequantizeLinear", [q, b.const(sv.reshape(())), b.const(np.zeros((), dtype=qdt))])
    return b.node("Mul", [b.cast(q, qdt, n.out_dtype), b.cast(scale, sdt, n.out_dtype)])


# -- shape ops ------------------------------------------------------------- #
@register_op("Reshape")
def _reshape(b: _Builder, n: _N) -> str:
    shape = list(n.attrs["shape"]) if isinstance(n.attrs["shape"], (tuple, list)) else [n.attrs["shape"]]
    allowzero = int(any(not isinstance(s, Sym) and int(s) == 0 for s in shape))
    return b.node("Reshape", [n.inputs[0], b.ints(shape)], allowzero=allowzero or None)


@register_op("Transpose")
def _transpose(b: _Builder, n: _N) -> str:
    axes = n.attrs.get("axes")
    if axes is None:
        return b.node("Transpose", [n.inputs[0]])
    return b.node("Transpose", [n.inputs[0]], perm=[int(a) % n.in_ranks[0] for a in axes])


@register_op("ExpandDims")
def _expand_dims(b: _Builder, n: _N) -> str:
    axis = n.attrs["axis"]
    axes = [axis] if isinstance(axis, (int, np.integer)) else list(axis)
    return b.node("Unsqueeze", [n.inputs[0], b.ints([int(a) % n.out_rank for a in axes])])


@register_op("Squeeze")
def _squeeze(b: _Builder, n: _N) -> str:
    axes = _axes_list(n.attrs.get("axis"), n.in_ranks[0])
    return b.node("Squeeze", [n.inputs[0]] + ([b.ints(axes)] if axes is not None else []))


def _merge_shape(b: _Builder, x: str, rank: int, start: int, end: int, middle: list[Any]) -> str:
    """Shape tensor ``x.shape[:start] + middle + x.shape[end:]`` (runtime for unknown dims)."""
    parts = []
    if start > 0:
        parts.append(b.shape_slice(x, 0, start))
    if middle:
        parts.append(b.ints(middle))
    if end < rank:
        parts.append(b.shape_slice(x, end, None))
    return parts[0] if len(parts) == 1 else b.node("Concat", parts, axis=0)


@register_op("Flatten")
def _flatten(b: _Builder, n: _N) -> str:
    x, r = n.inputs[0], n.in_ranks[0]
    if r == 0:
        return b.node("Reshape", [x, b.const([1], np.int64)])
    s, e = int(n.attrs["start_dim"]) % r, int(n.attrs["end_dim"]) % r
    if s == e:
        return b.node("Identity", [x])
    return b.node("Reshape", [x, _merge_shape(b, x, r, s, e + 1, [-1])])


@register_op("Unflatten")
def _unflatten(b: _Builder, n: _N) -> str:
    x, r = n.inputs[0], n.in_ranks[0]
    d = int(n.attrs["dim"]) % r
    return b.node("Reshape", [x, _merge_shape(b, x, r, d, d + 1, list(n.attrs["sizes"]))])


@register_op("Concatenate")
def _concatenate(b: _Builder, n: _N) -> str:
    axis = n.attrs.get("axis", 0)
    if axis is None:
        ins = [b.node("Reshape", [i, b.const([-1], np.int64)]) for i in _cast_inputs(b, n, n.out_dtype)]
        return b.node("Concat", ins, axis=0)
    return b.node("Concat", _cast_inputs(b, n, n.out_dtype), axis=int(axis))


@register_op("BroadcastTo")
def _broadcast_to(b: _Builder, n: _N) -> str:
    shape = n.attrs["shape"]
    shape = [shape] if isinstance(shape, (int, np.integer, Sym)) else list(shape)
    return b.node("Expand", [n.inputs[0], b.ints(shape)])


@register_op("Tile")
def _tile(b: _Builder, n: _N) -> str:
    reps = n.attrs["reps"]
    reps = [reps] if isinstance(reps, (int, np.integer, Sym)) else list(reps)
    x, r = n.inputs[0], n.in_ranks[0]
    if len(reps) < r:
        reps = [1] * (r - len(reps)) + reps
    elif len(reps) > r:
        x = b.node("Unsqueeze", [x, b.const(np.arange(len(reps) - r, dtype=np.int64))])
    return b.node("Tile", [x, b.ints(reps)])


@register_op("Repeat")
def _repeat(b: _Builder, n: _N) -> str:
    x, r, axis = n.inputs[0], n.in_ranks[0], n.attrs.get("axis")
    reps = n.attrs["repeats"]
    if not isinstance(reps, (int, np.integer, Sym)):
        raise OnnxExportError("Repeat: only a single repeat count is supported")
    if axis is None:
        x, r, axis = b.node("Reshape", [x, b.const([-1], np.int64)]), 1, 0
    axis = int(axis) % r
    u = b.node("Unsqueeze", [x, b.const([axis + 1], np.int64)])
    tiled = b.node("Tile", [u, b.ints([1] * (axis + 1) + [reps] + [1] * (r - axis - 1))])
    return b.node("Reshape", [tiled, _merge_shape(b, x, r, axis, axis + 1, [-1])])


@register_op("Pad")
def _pad(b: _Builder, n: _N) -> str:
    pw = [tuple(p) for p in n.attrs["pad_width"]]
    pads = [p[0] for p in pw] + [p[1] for p in pw]
    value = n.attrs.get("value", 0)
    return b.node("Pad", [n.inputs[0], b.ints(pads), b.scalar(value, n.out_dtype)], mode="constant")


@register_op("Flip")
def _flip(b: _Builder, n: _N) -> str:
    r = n.in_ranks[0]
    axes = _axes_list(n.attrs.get("axis"), r)
    axes = list(range(r)) if axes is None else axes
    k = len(axes)
    return b.node("Slice", [n.inputs[0], b.ints([-1] * k), b.ints([INT64_MIN] * k), b.ints(axes),
                            b.ints([-1] * k)])


def _trilu(upper: int) -> Translator:
    def tr(b: _Builder, n: _N) -> str:
        return b.node("Trilu", [n.inputs[0], b.int_scalar(n.attrs.get("k", 0))], upper=upper)

    return tr


_TRANSLATORS["Tril"] = _trilu(0)
_TRANSLATORS["Triu"] = _trilu(1)


@register_op("TakeAlongAxis")
def _take_along_axis(b: _Builder, n: _N) -> str:
    x, idx = n.inputs
    axis = n.attrs.get("axis")
    if axis is None:
        x, axis = b.node("Reshape", [x, b.const([-1], np.int64)]), 0
    else:
        axis = int(axis) % n.in_ranks[0]
        xs, ishape = n.in_shapes
        if any(i != axis and a != c for i, (a, c) in enumerate(zip(xs, ishape))):
            raise OnnxExportError("TakeAlongAxis with broadcasting indices is not supported by the ONNX exporter")
    return b.node("GatherElements", [x, b.cast(idx, n.in_dtypes[1], np.dtype(np.int64))], axis=int(axis))


# -- indexing ---------------------------------------------------------------- #
@register_op("GetItem")
def _getitem(b: _Builder, n: _N) -> str:
    spec = list(n.attrs["spec"])
    x, rank = n.inputs[0], n.in_ranks[0]
    idx_names, idx_dtypes, idx_ranks = n.inputs[1:], n.in_dtypes[1:], n.in_ranks[1:]
    # expand the ellipsis into full slices over the axes no other item consumes
    def consumed(s: tuple) -> int:
        if s[0] in ("s", "i"):
            return 1
        if s[0] == "t":
            return idx_ranks[s[1]] if idx_dtypes[s[1]] == np.bool_ else 1
        return 0

    n_consumed = sum(consumed(s) for s in spec)
    if any(s[0] == "e" for s in spec):
        k = next(i for i, s in enumerate(spec) if s[0] == "e")
        spec = spec[:k] + [("s", None, None, None)] * (rank - n_consumed) + spec[k + 1:]
    has_tensor = any(s[0] == "t" for s in spec)

    # 1) slices (and, without tensor indices, integer indices) via one Slice node
    starts, ends, axes, steps = [], [], [], []
    squeeze, newaxis_out = [], []
    adv: list[tuple[int, Any]] = []  # (input axis, ("int", v) | ("t", k))
    ax_i = out_pos = 0
    for s in spec:
        kind = s[0]
        if kind == "s":
            start, stop, step = s[1], s[2], s[3]
            step = 1 if step is None else step
            if not (start is None and stop is None and step == 1):
                if step > 0:
                    start = 0 if start is None else start
                    stop = INT64_MAX if stop is None else stop
                else:
                    start = INT64_MAX if start is None else start
                    stop = INT64_MIN if stop is None else stop
                starts.append(start)
                ends.append(stop)
                axes.append(ax_i)
                steps.append(step)
            ax_i += 1
            out_pos += 1
        elif kind == "i":
            if has_tensor:
                adv.append((ax_i, ("int", s[1])))
            else:
                v = s[1]
                starts.append(v)
                if isinstance(v, Sym):  # e.g. x[:, seq - 1]
                    ends.append(Sym(v.terms + ((1, ()),)))
                else:
                    ends.append(v + 1 if v != -1 else INT64_MAX)
                axes.append(ax_i)
                steps.append(1)
                squeeze.append(ax_i)
            ax_i += 1
        elif kind == "n":
            if has_tensor:
                raise OnnxExportError("indexing that mixes None/newaxis with tensor indices is not supported")
            newaxis_out.append(out_pos)
            out_pos += 1
        else:  # tensor index
            k = s[1]
            if idx_dtypes[k] == np.bool_:
                if idx_ranks[k] != 1:
                    raise OnnxExportError("boolean-mask indexing is only supported with 1-D masks")
                adv.append((ax_i, ("mask", k)))
            else:
                adv.append((ax_i, ("t", k)))
            ax_i += 1
    y = x
    if starts:
        y = b.node("Slice", [y, b.ints(starts), b.ints(ends), b.const(np.asarray(axes, dtype=np.int64)),
                             b.ints(steps)])
    if squeeze:
        y = b.node("Squeeze", [y, b.const(np.asarray(squeeze, dtype=np.int64))])
    if newaxis_out:
        y = b.node("Unsqueeze", [y, b.const(np.asarray(newaxis_out, dtype=np.int64))])
    if not adv:
        return y if y != x else b.node("Identity", [x])

    # 2) advanced indices
    masks = [a for a in adv if a[1][0] == "mask"]
    if masks:
        if len(adv) != 1:
            raise OnnxExportError("a boolean mask cannot be combined with other tensor/int indices")
        axis, (_, k) = adv[0]
        return b.node("Compress", [y, idx_names[k]], axis=axis)

    def index_tensor(item: tuple) -> str:
        if item[0] == "int":
            return b.int_scalar(item[1])
        k = item[1]
        return b.cast(idx_names[k], idx_dtypes[k], np.dtype(np.int64))

    if len(adv) == 1:
        axis, item = adv[0]
        return b.node("Gather", [y, index_tensor(item)], axis=axis)

    # several advanced indices: broadcast them, move the indexed axes to the front, GatherND
    tensors = [index_tensor(item) for _, item in adv]
    zero = None
    for t in tensors:
        z = b.node("Mul", [t, b.const(np.asarray(0, dtype=np.int64))])
        zero = z if zero is None else b.node("Add", [zero, z])
    stacked = b.node("Concat", [b.node("Unsqueeze", [b.node("Add", [t, zero]), b.const([-1], np.int64)])
                                for t in tensors], axis=-1)
    adv_axes = [a for a, _ in adv]
    rest = [a for a in range(rank) if a not in adv_axes]
    if adv_axes != list(range(len(adv_axes))):
        y = b.node("Transpose", [y], perm=adv_axes + rest)
    g = b.node("GatherND", [y, stacked])
    contiguous = adv_axes == list(range(adv_axes[0], adv_axes[0] + len(adv_axes)))
    if contiguous and adv_axes[0] > 0:
        # NumPy keeps the broadcast index dims where the (adjacent) indexed axes were
        first = adv_axes[0]
        bdims = n.out_rank - len(rest)
        perm = list(range(bdims, bdims + first)) + list(range(bdims)) + list(range(bdims + first, n.out_rank))
        g = b.node("Transpose", [g], perm=perm)
    return g


# -- creation (only reached when a shape is dynamic; static ones are folded) -- #
def _np_dtype(dt: Any, default: np.dtype) -> np.dtype:
    return np.dtype(dt) if dt is not None else default


@register_op("Full")
def _full(b: _Builder, n: _N) -> str:
    shape = n.attrs["shape"]
    shape = [shape] if isinstance(shape, (int, np.integer, Sym)) else list(shape)
    if isinstance(n.attrs["fill_value"], Sym):
        value = b.cast(b.int_scalar(n.attrs["fill_value"]), np.dtype(np.int64), n.out_dtype)
        return b.node("Expand", [value, b.ints(shape)])
    value = np.asarray([n.attrs["fill_value"]], dtype=n.out_dtype)
    return b.node("ConstantOfShape", [b.ints(shape)], value=value)


@register_op("FullLike")
def _full_like(b: _Builder, n: _N) -> str:
    value = np.asarray([n.attrs["fill_value"]], dtype=n.out_dtype)
    return b.node("ConstantOfShape", [b.node("Shape", [n.inputs[0]])], value=value)


@register_op("Arange")
def _arange(b: _Builder, n: _N) -> str:
    dt = n.out_dtype
    vals = []
    for k in ("start", "stop", "step"):
        v = n.attrs[k]
        if isinstance(v, Sym):
            vals.append(b.cast(b.int_scalar(v), np.dtype(np.int64), dt))
        else:
            vals.append(b.scalar(v, dt))
    return b.node("Range", vals)


@register_op("Eye")
def _eye(b: _Builder, n: _N) -> str:
    _require_static(n, "k")
    m = n.attrs["m"] if n.attrs.get("m") is not None else n.attrs["n"]
    base = b.node("ConstantOfShape", [b.ints([n.attrs["n"], m])], value=np.zeros(1, dtype=n.out_dtype))
    return b.node("EyeLike", [base], k=int(n.attrs.get("k", 0)))


_UNSUPPORTED_REASONS = {
    "Inv": "matrix inverse has no standard ONNX operator",
    "Solve": "linear solve has no standard ONNX operator",
    "Cholesky": "Cholesky has no standard ONNX operator",
    "Checkpoint": "activation checkpointing is a training construct",
    "IndexUpdate": "functional index updates (x.at[...]) are not supported by the ONNX exporter yet",
}


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def _probe(prog: Any, dims: dict[str, int]) -> tuple[dict[int, np.dtype], dict[int, tuple]]:
    """Run the graph once on synthetic inputs; record every value's dtype and shape."""
    from ..deploy import _probe_values

    return _probe_values(prog, dims)


def _value_info(name: str, dtype: np.dtype, shape: Sequence[Any]) -> dict:
    dims = []
    for s in shape:
        if isinstance(s, str):
            dims.append({"dim_param": s} if s != "?" else {})
        else:
            dims.append({"dim_value": int(s)})
    if dtype not in NP_TO_ONNX:
        raise OnnxExportError(f"value {name!r} has dtype {dtype}, which has no ONNX equivalent")
    return {"name": name, "type": {"tensor_type": {"elem_type": NP_TO_ONNX[dtype], "shape": {"dim": dims}}}}


def to_model_proto(prog: Any, *, doc_string: str = "", opset: int = OPSET, value_info: bool = True) -> dict:
    """Lower an :class:`~axyvora.deploy.ExportedProgram` to an ONNX ``ModelProto`` dict.

    With ``value_info`` the graph records the dtype and shape of every intermediate tensor
    that corresponds to an Axyvora value (dynamic axes by name), which viewers such as
    Netron or ``axyvora view`` display on the edges.
    """
    if opset != OPSET:
        raise ValueError(f"only opset {OPSET} is supported (got {opset})")
    graph = prog.graph
    dims = dict(getattr(prog, "example_dims", {}) or {})
    dtypes, shapes = _probe(prog, dims)

    unsupported = sorted({nd.op for nd in graph.nodes if nd.op not in _TRANSLATORS})
    if unsupported:
        reasons = "; ".join(f"{op}: {_UNSUPPORTED_REASONS.get(op, 'no ONNX lowering registered')}"
                            for op in unsupported)
        raise OnnxExportError(f"cannot export to ONNX — unsupported ops: {reasons}. Use "
                              "ax.onnx.register_op() to provide a lowering for custom ops.")

    dim_sources: dict[str, tuple[str, int]] = {}
    for spec in prog.inputs:
        for axis, s in enumerate(spec.shape):
            if isinstance(s, str):
                dim_sources.setdefault(s, (spec.name, axis))

    b = _Builder(dim_sources)
    names: dict[int, str] = {}
    input_names = [s.name for s in prog.inputs]
    output_names = [s.name for s in prog.outputs]
    b.reserved.update(input_names, output_names)
    for v, spec in zip(graph.inputs, prog.inputs):
        names[v] = spec.name
    used_init = set(input_names) | set(output_names)
    for v, arr in graph.constants.items():
        cname = prog.const_names.get(v, f"const_{v}")
        if cname in input_names or cname in output_names:
            cname = f"{cname}__w"
        if cname not in b.initializers:
            arr = np.asarray(arr)
            if arr.dtype not in NP_TO_ONNX:
                raise OnnxExportError(f"weight {cname!r} has dtype {arr.dtype}, which has no ONNX equivalent")
            b.initializers[cname] = np.asarray(arr, order="C")
        names[v] = cname
        used_init.add(cname)
    b.reserved.update(used_init)

    for node in graph.nodes:
        b.scope = getattr(node, "scope", "")
        view = _N(
            node.op, node.attrs, [names[i] for i in node.inputs], [dtypes[i] for i in node.inputs],
            [len(shapes[i]) for i in node.inputs], [shapes[i] for i in node.inputs], dtypes[node.output],
            len(shapes[node.output]),
            [np.asarray(graph.constants[i]) if i in graph.constants else None for i in node.inputs],
        )
        try:
            out = _TRANSLATORS[node.op](b, view)
        except OnnxExportError:
            raise
        except Exception as e:  # noqa: BLE001
            raise OnnxExportError(f"failed to lower {node.op} (attrs {node.attrs}): {e}") from e
        names[node.output] = out
    b.scope = ""

    # graph outputs: rename through Identity so that they carry the declared names
    for v, spec in zip(graph.outputs, prog.outputs):
        src = names[v]
        expected = np.dtype(spec.dtype)
        src = b.cast(src, dtypes[v], expected)
        b.nodes.append({"op_type": "Identity", "input": [src], "output": [spec.name],
                        "name": f"output_{spec.name}", "attribute": []})

    # drop initializers no node reads (e.g. weights replaced by a transposed copy)
    read = {i for nd in b.nodes for i in nd["input"]}
    inits = {k: v for k, v in b.initializers.items() if k in read}

    infos = []
    if value_info:
        shapes = prog.value_shapes() if hasattr(prog, "value_shapes") else None
        produced = {o for nd in b.nodes for o in nd["output"]}
        skip = set(input_names) | set(output_names) | set(inits)
        seen: set[str] = set()
        for v, name in names.items():
            if shapes is None or v not in shapes or name in skip or name in seen or name not in produced:
                continue
            dt, shp = shapes[v]
            if dt in NP_TO_ONNX:
                seen.add(name)
                infos.append(_value_info(name, dt, shp))
    graph_proto = {
        "name": "axyvora_graph",
        "node": b.nodes,
        "initializer": [tensor_proto(k, v) for k, v in inits.items()],
        "input": [_value_info(s.name, s.dtype, s.shape) for s in prog.inputs],
        "output": [_value_info(s.name, s.dtype, s.shape) for s in prog.outputs],
        "value_info": infos,
    }
    meta = [{"key": str(k), "value": v if isinstance(v, str) else json.dumps(v)}
            for k, v in (prog.metadata or {}).items()]
    return {
        "ir_version": IR_VERSION,
        "opset_import": [{"domain": "", "version": opset}]
        + [{"domain": d, "version": v} for d, v in sorted(b.domains.items())],
        "producer_name": "axyvora-ml",
        "producer_version": __version__,
        "doc_string": doc_string or None,
        "graph": graph_proto,
        "metadata_props": meta,
    }


def export(model: Any, example_inputs: Any = None, path: Optional[str] = None, *,
           input_names: Optional[Sequence[str]] = None, output_names: Optional[Sequence[str]] = None,
           dynamic_batch: bool = False, dynamic_axes: Optional[dict] = None, metadata: Optional[dict] = None,
           opset: int = OPSET, value_info: bool = True) -> bytes:
    """Export a model to ONNX and return the serialised ``ModelProto``.

    Args:
        model: an ``nn.Module`` or tensor function (traced with ``example_inputs``,
            exactly like :func:`axyvora.export`), an :class:`~axyvora.deploy.ExportedProgram`,
            or the path of an ``.axm`` file.
        example_inputs: required when ``model`` is a Module or function.
        path: if given, the ``.onnx`` file is written there (atomically).
        input_names, output_names, dynamic_batch, dynamic_axes, metadata:
            as for :func:`axyvora.export`; ignored when ``model`` is already exported.
        opset: ONNX opset of the default domain (currently 17).
        value_info: record intermediate tensor shapes in the file (shown by graph viewers).

    Returns:
        The ONNX model as bytes (loadable by ONNX Runtime or :func:`axyvora.onnx.load`).
    """
    from ..deploy import ExportedProgram
    from ..deploy import export as ax_export

    if isinstance(model, (str, os.PathLike)):
        prog = ExportedProgram.load(os.fspath(model))
    elif isinstance(model, ExportedProgram):
        prog = model
    else:
        if example_inputs is None:
            raise ValueError("example_inputs are required to export a Module or function")
        prog = ax_export(model, example_inputs, input_names=input_names, output_names=output_names,
                         dynamic_batch=dynamic_batch, dynamic_axes=dynamic_axes, metadata=metadata)
    data = encode("ModelProto", to_model_proto(prog, opset=opset, value_info=value_info))
    if len(data) > _PROTO_LIMIT:
        raise OnnxExportError("the model is larger than 2 GB, the protobuf size limit for a single ONNX file")
    if path is not None:
        _atomic_write(path, data)
    return data


def _atomic_write(path: Union[str, os.PathLike], data: bytes) -> None:
    path = os.fspath(path)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".onnx.part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, FILE_MODE)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
