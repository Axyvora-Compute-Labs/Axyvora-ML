"""Expectation values estimated from a finite number of measurements, as quantum hardware gives them."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .._state import RNG
from .._tensor import Function, _make
from ..ops._helpers import first_order_backward
from ._ops import _batch
from ._program import CircuitError, parse, rotation_spec, shift_rule
from ._simulator import run
from .observables import _parse_observable

__all__ = ["Sampled", "measurement_groups"]

#: measuring in the X or Y basis: rotate it onto Z first
_TO_Z = {"X": "h {0}", "Y": "sdg {0}; h {0}"}


def measurement_groups(observables: list) -> list:
    """Split all Pauli words into groups that one measurement setting serves: ``[(bases, words)]``.

    Words go together when they ask for the same basis on every qubit they share (first fit, longest first).
    """
    words = sorted({w for o in observables for w in o.terms if w}, key=lambda w: (-len(w), w))
    groups: list = []
    for w in words:
        for bases, _members in groups:
            if all(bases.get(q, p) == p for q, p in w):
                break
        else:
            bases, members = {}, []
            groups.append((bases, members))
        bases.update(dict(w))
        members.append(w)
    return groups


def estimate(program: str, measure: str, angles: np.ndarray, amplitudes: Optional[np.ndarray], shots: int,
             rng: Any) -> np.ndarray:
    """``(batch, M)`` estimates: every measurement setting is run ``shots`` times for each circuit."""
    if not measure.startswith("expval "):
        raise CircuitError("shots apply to expectation values; sample probabilities with Circuit.sample")
    observables = [_parse_observable(t) for t in measure[7:].split(";")]
    out = np.zeros((len(angles), len(observables)))
    for m, o in enumerate(observables):
        out[:, m] = o.terms.get((), 0.0)
    for bases, words in measurement_groups(observables):
        wires = sorted(bases)
        turned = "; ".join([program] + [_TO_Z[bases[q]].format(q) for q in wires if bases[q] != "Z"])
        p = run(turned, "probs " + " ".join(map(str, wires)), angles, amplitudes)[0].astype(np.float64)
        p = np.clip(p, 0, None)
        counts = rng.multinomial(shots, p / p.sum(axis=1, keepdims=True)) / shots
        outcome = np.arange(1 << len(wires))
        for w in words:
            sign = np.ones(len(outcome))
            for q, _ in w:
                sign *= 1 - 2 * (outcome >> (len(wires) - 1 - wires.index(q)) & 1)
            value = counts @ sign
            for m, o in enumerate(observables):
                if w in o.terms:
                    out[:, m] += o.terms[w] * value
    return out


class Sampled(Function):
    """:class:`Measure` with finite shots. The gradient runs the shifted circuits with the same number of shots."""

    op_name = "axyvora.quantum.Sampled"

    @staticmethod
    def forward(ctx, angles, amplitudes=None, *, program, measure, shots, rng):
        lead, (x, a) = _batch(angles, amplitudes)
        out = estimate(program, measure, x, a, shots, rng or RNG.generator)
        return out.reshape(lead + out.shape[1:]).astype(angles.dtype)

    @staticmethod
    def backward(ctx, g):
        if not first_order_backward():
            raise RuntimeError("gradients estimated from shots are first order and cannot be traced: use shots=None "
                               "for higher derivatives, jit and export")
        if len(ctx.inputs) > 1 and ctx.inputs[1].requires_grad:
            raise RuntimeError("gradients with respect to an initial state need shots=None")
        at = ctx.attrs
        angles = ctx.inputs[0].data
        lead, (x, a, ga) = _batch(angles, ctx.inputs[1].data if len(ctx.inputs) > 1 else None, g.data)
        rng = at["rng"] or RNG.generator
        out = np.zeros_like(x)
        for ins in parse(at["program"]).instructions:
            if ins.slot is not None:
                for c, s in shift_rule(rotation_spec(ins)):
                    moved = x.copy()
                    moved[:, ins.slot] += s
                    f = estimate(at["program"], at["measure"], moved, a, at["shots"], rng)
                    out[:, ins.slot] += c * (f * ga).sum(axis=1)
        grad = _make(out.reshape(angles.shape).astype(angles.dtype))
        return (grad,) if len(ctx.inputs) == 1 else (grad, None)
