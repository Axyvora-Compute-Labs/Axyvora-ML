"""Circuits in standard ONNX operators, so ONNX Runtime (or any other runtime) can run hybrid models."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..onnx.export import OnnxExportError, register_op
from ._program import FIXED, fixed_matrix, parse, rotation_spec
from .observables import _masks, _parse_observable, _signs

#: larger circuits would write index tables of 2**(n + 1) entries per gate into the file
ONNX_MAX_QUBITS = 12


def _lower_onnx(b: Any, n: Any) -> str:
    """The state as a real tensor ``(..., 2 * 2**n)`` (real parts, then imaginary parts).

    Gates that move amplitudes and multiply them by +-1 or +-i (most fixed gates, and the generators of all
    rotations) are one Gather and one Mul. Other matrices are a MatMul over the gate's qubits.
    """
    program = parse(n.attrs["program"])
    if program.noisy:
        raise OnnxExportError("circuits with noise channels have no ONNX form; export the circuit without them")
    if program.n_qubits > ONNX_MAX_QUBITS:
        raise OnnxExportError(f"ONNX export of circuits supports up to {ONNX_MAX_QUBITS} qubits, "
                              f"got {program.n_qubits}; .axm files have no such limit")
    nq, size, dt = program.n_qubits, 1 << program.n_qubits, np.dtype(n.out_dtype)
    k = np.arange(size)
    rank = n.in_ranks[0]

    def axes(v: int) -> str:
        return b.const([v], np.int64)

    def gather(x: str, index: np.ndarray) -> str:
        return x if np.array_equal(index, np.arange(2 * size)) else \
            b.node("Gather", [x, b.const(index, np.int64)], axis=-1)

    def scale(x: str, factor: np.ndarray) -> str:
        return x if np.all(factor == 1) else b.node("Mul", [x, b.const(factor.astype(dt))])

    def permute(x: str, source: np.ndarray, c: np.ndarray) -> str:
        """``y[k] = c[k] * x[source[k]]``, with every ``c[k]`` real or imaginary."""
        real = np.abs(c.imag) <= np.abs(c.real)
        index = np.concatenate([np.where(real, source, source + size), np.where(real, source + size, source)])
        return scale(gather(x, index), np.concatenate([np.where(real, c.real, -c.imag), c.real + c.imag * ~real]))

    def constant(x: str, m: np.ndarray, wires: tuple) -> str:
        """A matrix on ``wires``."""
        bits = [nq - 1 - w for w in wires]  # the gate's qubits as bit positions, most significant first
        inner = np.zeros(size, dtype=np.int64)
        for p in bits:
            inner = inner * 2 + (k >> p & 1)
        spread = np.array([sum((i >> j & 1) << p for j, p in enumerate(reversed(bits))) for i in range(len(m))])
        rest = k & ~int(spread[-1])
        if np.all((np.abs(m) > 1e-15).sum(axis=1) == 1):
            source = np.argmax(np.abs(m), axis=1)
            c = m[np.arange(len(m)), source]
            if np.all(np.minimum(np.abs(c.real), np.abs(c.imag)) < 1e-15):
                return permute(x, rest | spread[source[inner]], c[inner])
        block = np.unique(rest)[:, None] | spread[None]  # (other qubits, gate's qubits) -> amplitude
        order = np.concatenate([block, block + size], axis=1).reshape(-1)
        matrix = np.block([[m.real.T, m.imag.T], [-m.imag.T, m.real.T]])
        lead = [0] * (rank - 1)  # 0: keep the batch dimension
        x = b.node("Reshape", [gather(x, order), b.const(lead + [len(block), 2 * len(m)], np.int64)])
        x = b.node("MatMul", [x, b.const(matrix.astype(dt))])
        return gather(b.node("Reshape", [x, b.const(lead + [2 * size], np.int64)]), np.argsort(order))

    def total(parts: list) -> str:
        out = parts[0]
        for p in parts[1:]:
            out = b.node("Add", [out, p])
        return out

    def rotation(x: str, ins: Any) -> str:
        """``exp(-i phi G) x = x + (cos(phi) - 1) P x + sin(phi) (-i G x)``; ``P`` selects where the controls hold."""
        spec = rotation_spec(ins)
        flips, s, phase = _masks([(q, f) for q, f in zip(ins.wires, spec.factors) if f in "XYZ"], nq)
        holds = np.ones(size)
        for q, f in zip(ins.wires, spec.factors):
            if f in "01":
                holds *= (k >> (nq - 1 - q) & 1) == int(f)
        turned = permute(x, k ^ flips, -1j * phase * _signs(nq, s) * holds)
        if ins.slot is None:
            cos, sin = (b.scalar(v, dt) for v in (math.cos(spec.coef * ins.value), math.sin(spec.coef * ins.value)))
        else:
            phi = b.node("Mul", [b.node("Slice", [angles, axes(ins.slot), axes(ins.slot + 1), axes(-1)]),
                                 b.scalar(spec.coef, dt)])
            cos, sin = b.node("Cos", [phi]), b.node("Sin", [phi])
        turned = b.node("Mul", [sin, turned])
        if np.all(holds == 1):
            return b.node("Add", [b.node("Mul", [cos, x]), turned])
        change = b.node("Mul", [b.node("Sub", [cos, b.scalar(1, dt)]), scale(x, np.tile(holds, 2))])
        return total([x, change, turned])

    angles = b.cast(n.inputs[0], n.in_dtypes[0], dt)
    if len(n.inputs) > 1:
        amps = b.cast(n.inputs[1], n.in_dtypes[1], dt)
        state = b.node("Concat", [amps, b.node("Mul", [amps, b.scalar(0, dt)])], axis=-1)
    else:  # |0...0>, with the batch shape of the angles
        start = np.zeros(2 * size, dtype=dt)
        start[0] = 1
        state = b.const(start)
        if rank > 1:
            lead = b.shape_slice(n.inputs[0], 0, rank - 1)
            state = b.node("Expand", [state, b.node("Concat", [lead, axes(2 * size)], axis=0)])
    for ins in program.instructions:
        if ins.name in FIXED or ins.name == "unitary":
            state = constant(state, fixed_matrix(ins), ins.wires)
        else:
            state = rotation(state, ins)
    kind, _, rest = n.attrs["measure"].partition(" ")
    if kind == "probs":
        wires = [int(w) for w in rest.split()]
        index = np.zeros(size, dtype=np.int64)
        for w in wires:
            index = index * 2 + (k >> (nq - 1 - w) & 1)
        table = np.zeros((2 * size, 1 << len(wires)), dtype=dt)
        table[np.arange(2 * size), np.tile(index, 2)] = 1
        return b.node("MatMul", [b.node("Mul", [state, state]), b.const(table)])
    columns = []
    observables = [_parse_observable(t) for t in rest.split(";")]
    groups: dict = {}  # terms with the same flips and parity share one product of amplitudes
    for m, ob in enumerate(observables):
        for t, c in ob.terms.items():
            x, s, phase = _masks(t, nq)
            table = groups.setdefault((x, complex(phase).imag != 0), np.zeros((size, len(observables))))
            table[:, m] += c * (complex(phase).imag or complex(phase).real) * _signs(nq, s)
    for (x, imag), table in groups.items():
        source = k ^ x
        # Re(conj(a) b) = re re' + im im'; -Im(conj(a) b) = im re' - re im'
        index = np.concatenate([source + size, source]) if imag else np.concatenate([source, source + size])
        weight = np.concatenate([-table, table]) if imag else np.concatenate([table, table])
        if x == 0 and not imag:
            other = state
        else:
            other = b.node("Gather", [state, b.const(index, np.int64)], axis=-1)
        columns.append(b.node("MatMul", [b.node("Mul", [state, other]), b.const(weight.astype(dt))]))
    if not columns:  # the zero observable
        return b.node("MatMul", [state, b.const(np.zeros((2 * size, len(observables)), dtype=dt))])
    return total(columns)


register_op("axyvora.quantum.Measure")(_lower_onnx)
