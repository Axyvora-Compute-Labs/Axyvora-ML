"""Circuits as primitive ops: one graph node per circuit evaluation.

``Measure(angles[, amplitudes])`` returns a circuit's results, ``MeasureVJP`` their gradient. Both are
ordinary :class:`~axyvora._tensor.Function` s, so autograd, ``ax.jit``, ``vmap``, ``.axm`` export and
``InferenceSession`` treat a circuit like any other op. Their dotted names let a process that never
imported ``axyvora.quantum`` load a model that contains one.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .. import batching as _batching
from .. import ops as _ops
from .._tensor import Function, Tensor, _make
from ..ops._helpers import first_order_backward
from ._program import CircuitError, parse, rotation_spec, shift_rule
from ._simulator import run, run_vjp

__all__ = ["Measure", "MeasureVJP"]


def _batch(angles: np.ndarray, amplitudes: Optional[np.ndarray], *more: np.ndarray) -> tuple:
    """Flatten the leading (batch) dimensions; float32 and float64 are computed as such, the rest as float32."""
    if angles.dtype.kind != "f":
        raise TypeError(f"circuit angles must be floating point, got {angles.dtype}")
    dtype = np.float64 if angles.dtype == np.float64 else np.float32
    lead = angles.shape[:-1]
    count = int(np.prod(lead, dtype=np.int64))
    arrays = []
    for a in (angles, amplitudes) + more:
        if a is None:
            arrays.append(None)
            continue
        if a.shape[:-1] != lead:
            raise CircuitError(f"batch dimensions differ: {lead} and {a.shape[:-1]}")
        arrays.append(a.reshape(count, a.shape[-1]).astype(dtype, copy=False))
    return lead, arrays


class Measure(Function):
    """``(..., P)`` angles, optionally ``(..., 2**n)`` real initial amplitudes, to ``(..., M)`` results."""

    op_name = "axyvora.quantum.Measure"

    @staticmethod
    def forward(ctx, angles, amplitudes=None, *, program, measure):
        lead, (x, a) = _batch(angles, amplitudes)
        out, kept = run(program, measure, x, a, keep=getattr(ctx, "requires_grad", False))
        if kept is not None:
            ctx.save_for_backward(kept)
        return out.reshape(lead + out.shape[1:]).astype(angles.dtype, copy=False)

    @staticmethod
    def backward(ctx, g):
        inputs, attrs = ctx.inputs, ctx.attrs
        if first_order_backward() and ctx.__dict__.get("saved"):
            angles = inputs[0].data
            lead, (x, a, ga) = _batch(angles, inputs[1].data if len(inputs) > 1 else None, g.data)
            flat = run_vjp(attrs["program"], attrs["measure"], x, ga, a, ctx.saved[0])
            grads = _make(flat.reshape(lead + flat.shape[1:]).astype(angles.dtype, copy=False))
        else:
            grads = MeasureVJP.apply(g, *inputs, **attrs)
        return _split(grads, inputs)


class MeasureVJP(Function):
    """``J^T g``: the gradient with respect to the angles and, in further columns, the amplitudes."""

    op_name = "axyvora.quantum.MeasureVJP"

    @staticmethod
    def forward(ctx, g, angles, amplitudes=None, *, program, measure):
        lead, (x, a, ga) = _batch(angles, amplitudes, g)
        out = run_vjp(program, measure, x, ga, a)
        return out.reshape(lead + out.shape[1:]).astype(angles.dtype, copy=False)

    @staticmethod
    def backward(ctx, h):
        # <h, J^T g> is linear in g with derivative J h; its derivative along the inputs is the derivative
        # of J^T g in the direction h. Both are directional derivatives of circuits: exact shift rules.
        g, inputs, attrs = ctx.inputs[0], ctx.inputs[1:], ctx.attrs
        dg = _directional(lambda *z: Measure.apply(*z, **attrs), inputs, h, attrs["program"])

        def vjp(*z: Tensor) -> Tensor:
            return MeasureVJP.apply(_ops.broadcast_to(g, z[0].shape[:-1] + g.shape[-1:]), *z, **attrs)

        return (dg,) + _split(_directional(vjp, inputs, h, attrs["program"]), inputs)


def _split(grads: Tensor, inputs: tuple) -> tuple:
    if len(inputs) == 1:
        return (grads,)
    p = inputs[0].shape[-1]
    return grads[..., :p], grads[..., p:]


def _directional(f: Any, inputs: tuple, h: Tensor, program: str) -> Tensor:
    """``d/dt f(inputs + t * h)`` at ``t = 0``, from evaluations of ``f`` itself, so it can be differentiated again."""
    angles = inputs[0]
    lead, p = angles.shape[:-1], angles.shape[-1]
    slot, coef, shifts = [], [], []
    for ins in parse(program).instructions:
        if ins.slot is not None:
            for c, s in shift_rule(rotation_spec(ins)):
                slot.append(ins.slot)
                coef.append(c)
                shifts.append(s)
    out = None
    if slot:
        rows = len(slot)
        offsets = np.zeros((rows,) + (1,) * len(lead) + (p,), dtype=angles.dtype)
        offsets[(np.arange(rows),) + (0,) * len(lead) + (np.array(slot),)] = shifts
        moved = [angles[None] + _make(offsets)]
        moved += [_ops.broadcast_to(a[None], (rows,) + a.shape) for a in inputs[1:]]
        weights = h[..., np.array(slot)] * _make(np.array(coef, dtype=angles.dtype))
        out = (_ops.moveaxis(weights, -1, 0)[..., None] * f(*moved)).sum(axis=0)
    if len(inputs) > 1:  # results are quadratic in the amplitudes, so a central difference is exact
        d = h[..., p:]
        part = (f(angles, inputs[1] + d) - f(angles, inputs[1] - d)) * 0.5
        out = part if out is None else out + part
    if out is None:  # neither angles nor amplitudes: constant
        out = f(*inputs) * 0.0
    return out


def _vmap_rule(fn: Any, ins: list, bs: list, attrs: dict, n: int) -> Tensor:
    return fn.apply(*[_batching._materialize(t, b, n) for t, b in zip(ins, bs)], **attrs)  # leading axes are batches


for _fn in (Measure, MeasureVJP):
    _batching.RULES[_fn.op_name] = _vmap_rule
