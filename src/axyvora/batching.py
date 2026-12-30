"""Batched execution of traced graphs for :func:`axyvora.vmap`.

``vmap(f)`` traces ``f`` once on a single example (a graph of primitive ops) and
replays that graph on the whole batch. Every value is either *unbatched* (the
same for all examples) or *batched* with the batch dimension on axis 0. Ops
with a batching rule run once for the whole batch; any other op runs once per
example and the results are stacked, so the rest of the graph stays batched.
Replay uses ordinary tensor operations, so batched results are differentiable.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from . import ops as _ops
from ._tensor import OP_REGISTRY, Tensor

__all__ = ["run_batched", "RULES"]

ELEMENTWISE = {
    "Abs", "Add", "Sub", "Mul", "Div", "Pow", "PowScalar", "Neg", "Exp", "Log", "Log1p", "Expm1", "Sqrt",
    "Reciprocal", "Sin", "Cos", "Tan", "Tanh", "Sigmoid", "Relu", "Gelu", "Silu", "Softplus", "LogSigmoid", "Elu",
    "LeakyRelu", "Erf", "Arctan", "Sign", "Floor", "Ceil", "Round", "Clip", "Maximum", "Minimum", "Remainder",
    "FloorDivide", "Where", "Equal", "NotEqual", "Greater", "GreaterEqual", "Less", "LessEqual", "LogicalAnd",
    "LogicalOr", "LogicalXor", "LogicalNot", "IsNan", "IsInf", "IsFinite", "NanToNum", "Cast", "CastNoGrad",
    "Identity", "Copy", "StopGradient", "ReluBackward", "GeluBackward", "LeakyReluBackward", "ClipBackward",
    "FullLike",
}
AXIS_OPS = {"Sum", "Mean", "Max", "Min", "Prod", "Var", "LogSumExp", "All", "Any", "ArgMax", "ArgMin", "Softmax",
            "LogSoftmax", "Cumsum", "ArgSort"}


class _Unbatchable(Exception):
    """The rule cannot handle this case; use the per-example loop for the op."""


def _ln(t: Tensor, b: bool) -> int:
    return t.ndim - 1 if b else t.ndim


def _lift(t: Tensor, b: bool, rank: int) -> Tensor:
    """Insert singleton axes after the batch axis so a batched value has logical rank ``rank``."""
    if not b or _ln(t, b) >= rank:
        return t
    return t.reshape((t.shape[0],) + (1,) * (rank - _ln(t, b)) + t.shape[1:])


def _materialize(t: Tensor, b: bool, n: int) -> Tensor:
    return t if b else _ops.broadcast_to(t[None], (n,) + t.shape)


def _shift(axis: Any, rank: int) -> Any:
    if isinstance(axis, (int, np.integer)):
        return int(axis) % max(rank, 1) + 1
    return tuple(int(a) % max(rank, 1) + 1 for a in axis)


def _elementwise(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    rank = max(_ln(t, b) for t, b in zip(ins, bs))
    return fn.apply(*[_lift(t, b, rank) for t, b in zip(ins, bs)], **attrs)


def _axis_op(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    (x,) = ins
    rank = _ln(x, True)
    a = dict(attrs)
    if a.get("axis") is None:
        if fn.op_name in ("ArgMax", "ArgMin", "Cumsum", "ArgSort") or "axis" not in a:
            raise _Unbatchable
        a["axis"] = tuple(range(1, rank + 1))  # reduce every logical axis, keep the batch axis
        return fn.apply(x, **a)
    a["axis"] = _shift(a["axis"], rank)
    return fn.apply(x, **a)


def _matmul(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    a, b = ins
    ba, bb = bs
    la, lb = _ln(a, ba), _ln(b, bb)
    if la == 0 or lb == 0:
        raise _Unbatchable
    sq_a = la == 1
    sq_b = lb == 1
    if sq_a:  # (k,) -> (1, k)
        a = a.reshape((a.shape[0], 1) + a.shape[1:]) if ba else a.reshape((1,) + a.shape)
        la = 2
    if sq_b:  # (k,) -> (k, 1)
        b = b.reshape(b.shape + (1,))
        lb = 2
    rank = max(la, lb)
    if ba:
        a = _lift(a, True, rank)
    if bb:
        b = _lift(b, True, rank)
    out = _ops.matmul(a, b)
    if sq_b:
        out = out[..., 0]
    if sq_a:
        out = out[..., 0, :] if not sq_b else out[..., 0]
    return out


def _linear(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    if not any(bs[1:]):
        return fn.apply(*ins, **attrs)
    x, w = ins[0], ins[1]
    out = _matmul(None, [x, w.swapaxes(-1, -2)], [bs[0], bs[1]], {}, n)
    if len(ins) > 2:
        out = _elementwise(OP_REGISTRY["Add"], [out, ins[2]], [True, bs[2]], {}, n)
    return out


def _reshape(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    shape = attrs["shape"]
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    return ins[0].reshape((ins[0].shape[0],) + shape)


def _transpose(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    x = ins[0]
    rank = _ln(x, True)
    axes = attrs.get("axes")
    axes = tuple(range(rank - 1, -1, -1)) if axes is None else tuple(int(a) % rank for a in axes)
    return fn.apply(x, axes=(0,) + tuple(a + 1 for a in axes))


def _expand_dims(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    x = ins[0]
    axis = attrs["axis"]
    axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
    out_rank = _ln(x, True) + len(axes)
    return fn.apply(x, axis=tuple(sorted(int(a) % out_rank + 1 for a in axes)))


def _squeeze(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    x = ins[0]
    rank = _ln(x, True)
    axis = attrs.get("axis")
    if axis is None:
        axis = tuple(i for i in range(rank) if x.shape[i + 1] == 1)
    elif isinstance(axis, (int, np.integer)):
        axis = (axis,)
    return fn.apply(x, axis=tuple(int(a) % rank + 1 for a in axis))


def _flatten(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    x = ins[0]
    rank = _ln(x, True)
    if rank == 0:
        raise _Unbatchable
    return fn.apply(x, start_dim=int(attrs["start_dim"]) % rank + 1, end_dim=int(attrs["end_dim"]) % rank + 1)


def _concatenate(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    axis = attrs.get("axis", 0)
    if axis is None:
        raise _Unbatchable
    rank = max(_ln(t, b) for t, b in zip(ins, bs))
    xs = [_materialize(t, b, n) for t, b in zip(ins, bs)]
    return fn.apply(*xs, axis=int(axis) % rank + 1)


def _broadcast_to(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    shape = attrs["shape"]
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    x = _lift(ins[0], True, len(shape))
    return fn.apply(x, shape=(n,) + shape)


def _getitem(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    spec = list(attrs["spec"])
    x, idx = ins[0], ins[1:]
    if any(bs[1:]):
        # x unbatched, one batched integer index tensor in first position: x[ids] is already batch-first
        if bs[0] or len(idx) != 1 or spec[0][0] != "t" or idx[0].dtype == np.bool_:
            raise _Unbatchable
        return fn.apply(x, *idx, **attrs)
    tensor_pos = [i for i, s in enumerate(spec) if s[0] in ("t", "i")]
    if sum(1 for s in spec if s[0] == "t") and tensor_pos != list(range(tensor_pos[0], tensor_pos[-1] + 1)):
        raise _Unbatchable  # non-adjacent advanced indices move dims to the front
    return fn.apply(x, *idx, **{**attrs, "spec": (("s", None, None, None),) + tuple(spec)})


def _getitem_backward(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    if any(bs[1:]):
        raise _Unbatchable
    g = ins[0]
    spec = list(attrs["spec"])
    tensor_pos = [i for i, s in enumerate(spec) if s[0] in ("t", "i")]
    if sum(1 for s in spec if s[0] == "t") and tensor_pos != list(range(tensor_pos[0], tensor_pos[-1] + 1)):
        raise _Unbatchable
    return fn.apply(g, *ins[1:], spec=(("s", None, None, None),) + tuple(spec), shape=(n,) + tuple(attrs["shape"]))


def _take_along_axis(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    x, idx = (_materialize(t, b, n) for t, b in zip(ins, bs))
    axis = attrs.get("axis")
    if axis is None:
        raise _Unbatchable
    return fn.apply(x, idx, axis=int(axis) % (x.ndim - 1) + 1)


def _scatter_add_along_axis(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    g, idx = (_materialize(t, b, n) for t, b in zip(ins, bs))
    shape = tuple(attrs["shape"])
    return fn.apply(g, idx, shape=(n,) + shape, axis=int(attrs["axis"]) % len(shape) + 1)


def _merge_batch(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    """Ops on (N, ...) inputs (conv, pooling) with unbatched weights: fold the vmap axis into N."""
    if any(bs[1:]):
        raise _Unbatchable
    x = ins[0]
    flat = x.reshape((n * x.shape[1],) + x.shape[2:])
    out = fn.apply(flat, *ins[1:], **attrs)
    return out.reshape((n, x.shape[1]) + out.shape[1:])


RULES: dict[str, Callable[..., Tensor]] = {
    "MatMul": _matmul, "Linear": _linear, "Reshape": _reshape, "Transpose": _transpose, "ExpandDims": _expand_dims,
    "Squeeze": _squeeze, "Flatten": _flatten, "Concatenate": _concatenate, "BroadcastTo": _broadcast_to,
    "GetItem": _getitem, "GetItemBackward": _getitem_backward, "TakeAlongAxis": _take_along_axis,
    "ScatterAddAlongAxis": _scatter_add_along_axis, "Conv2d": _merge_batch, "MaxPool2d": _merge_batch,
    "AvgPool2d": _merge_batch, "ConvTranspose2d": _merge_batch,
}
for _op in ELEMENTWISE:
    RULES[_op] = _elementwise
for _op in AXIS_OPS:
    RULES[_op] = _axis_op


def _loop(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    outs = [fn.apply(*[t[i] if b else t for t, b in zip(ins, bs)], **attrs) for i in range(n)]
    return _ops.stack(outs, axis=0)


def run_batched(graph: Any, inputs: list[Tensor], batched: list[bool], n: int,
                stats: Optional[dict] = None) -> tuple[list[Tensor], list[bool]]:
    """Execute ``graph`` on ``inputs`` (batched ones carry the batch on axis 0)."""
    env: dict[int, tuple[Tensor, bool]] = {}
    for v, t, b in zip(graph.inputs, inputs, batched):
        env[v] = (t, b)
    for v, t in graph.constants.items():
        env[v] = (t, False)
    for node in graph.nodes:
        vals = [env[i] for i in node.inputs]
        ins = [t for t, _ in vals]
        bs = [b for _, b in vals]
        fn = node.fn
        if not any(bs):
            env[node.output] = (fn.apply(*ins, **node.attrs), False)
            continue
        rule = RULES.get(node.op)
        out = None
        if rule is not None:
            try:
                out = rule(fn, ins, bs, node.attrs, n)
                if stats is not None:
                    stats["batched"] = stats.get("batched", 0) + 1
            except _Unbatchable:
                out = None
        if out is None:
            out = _loop(fn, ins, bs, node.attrs, n)
            if stats is not None:
                stats.setdefault("looped", []).append(node.op)
        env[node.output] = (out, True)
    return [env[o][0] for o in graph.outputs], [env[o][1] for o in graph.outputs]
