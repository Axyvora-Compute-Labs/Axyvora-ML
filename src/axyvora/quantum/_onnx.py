"""Circuits in standard ONNX operators, so ONNX Runtime (or any other runtime) can run hybrid models."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..onnx.export import OnnxExportError, register_op
from ._program import fixed_matrix, parse, rotation_spec
from .observables import _masks, _parse_observable, _signs

#: larger circuits would write index tables of 2**(n + 1) entries per gate into the file
ONNX_MAX_QUBITS = 12


def _pauli_terms(ins: Any) -> list:
    """A gate as ``[(coefficient, (x, s, phase))]`` over Pauli words, from its matrix."""
    m = fixed_matrix(ins)
    k = len(ins.wires)
    out = []
    for i in range(4 ** k):
        word = [(j, "IXYZ"[i >> (2 * (k - 1 - j)) & 3]) for j in range(k)]
        word = [(j, p) for j, p in word if p != "I"]
        x, s, phase = _masks(word, k)
        rows = np.arange(1 << k)
        c = np.sum(m[rows, rows ^ x] * np.conj(phase * _signs(k, s))) / (1 << k)  # tr(P^dagger m) / 2**k
        if abs(c) > 1e-15:
            out.append((complex(c), [(ins.wires[j], p) for j, p in word]))
    return out


def _lower_onnx(b: Any, n: Any) -> str:
    """The state as a real tensor ``(..., 2 * 2**n)`` (real parts, then imaginary parts).

    A Pauli word permutes the amplitudes and changes signs, so every gate becomes a few Gather and Mul nodes,
    and a rotation adds the Cos and Sin of its angle.
    """
    program = parse(n.attrs["program"])
    if program.noisy:
        raise OnnxExportError("circuits with noise channels have no ONNX form; export the circuit without them")
    if program.n_qubits > ONNX_MAX_QUBITS:
        raise OnnxExportError(f"ONNX export of circuits supports up to {ONNX_MAX_QUBITS} qubits, "
                              f"got {program.n_qubits}; .axm files have no such limit")
    nq, size, dt = program.n_qubits, 1 << program.n_qubits, np.dtype(n.out_dtype)
    k = np.arange(size)

    def axes(v: int) -> str:
        return b.const([v], np.int64)

    def word(x: str, terms: list, scale: complex) -> str:
        """``scale * P |x>`` for a real or imaginary scale."""
        flips, s, phase = _masks(terms, nq)
        c = scale * phase
        sign = _signs(nq, s)
        source = k ^ flips
        if abs(c.imag) <= 1e-15 * abs(c):
            index, factor = np.concatenate([source, source + size]), np.concatenate([sign, sign]) * c.real
        else:  # i * (re + i im) = -im + i re
            index, factor = np.concatenate([source + size, source]), np.concatenate([-sign, sign]) * c.imag
        if np.any(index != np.arange(2 * size)):
            x = b.node("Gather", [x, b.const(index, np.int64)], axis=-1)
        return x if np.all(factor == 1) else b.node("Mul", [x, b.const(factor.astype(dt))])

    def total(parts: list) -> str:
        out = parts[0]
        for p in parts[1:]:
            out = b.node("Add", [out, p])
        return out

    angles = b.cast(n.inputs[0], n.in_dtypes[0], dt)
    if len(n.inputs) > 1:
        amps = b.cast(n.inputs[1], n.in_dtypes[1], dt)
        state = b.node("Concat", [amps, b.node("Mul", [amps, b.scalar(0, dt)])], axis=-1)
    else:  # |0...0>, with the batch shape of the angles
        start = np.zeros(2 * size, dtype=dt)
        start[0] = 1
        rank = n.in_ranks[0]
        if rank > 1:
            lead = b.shape_slice(n.inputs[0], 0, rank - 1)
            state = b.node("Expand", [b.const(start), b.node("Concat", [lead, axes(2 * size)], axis=0)])
        else:
            state = b.const(start)
    for ins in program.instructions:
        if ins.slot is None:
            terms = _pauli_terms(ins)
            parts = [word(state, t, part) for c, t in terms for part in (c.real, 1j * c.imag) if abs(part) > 1e-15]
            state = total(parts)
            continue
        spec = rotation_spec(ins)
        # exp(-i phi G) = 1 + (cos(phi) - 1) G^2 - i sin(phi) G, with projectors as sums of words
        words = [(1.0, [])]
        proj = [(1.0, [])]
        for q, f in zip(ins.wires, spec.factors):
            if f in "XYZ":
                words = [(c, t + [(q, f)]) for c, t in words]
            else:
                half = 0.5 if f == "0" else -0.5
                words = [(c * w, t + e) for c, t in words for w, e in ((0.5, []), (half, [(q, "Z")]))]
                proj = [(c * w, t + e) for c, t in proj for w, e in ((0.5, []), (half, [(q, "Z")]))]
        phi = b.node("Mul", [b.node("Slice", [angles, axes(ins.slot), axes(ins.slot + 1), axes(-1)]),
                             b.scalar(spec.coef, dt)])
        cos, sin = b.node("Cos", [phi]), b.node("Sin", [phi])
        moved = b.node("Mul", [sin, total([word(state, t, -1j * c) for c, t in words])])
        if len(proj) == 1:
            state = b.node("Add", [b.node("Mul", [cos, state]), moved])
        else:
            inside = total([word(state, t, c) for c, t in proj])
            change = b.node("Mul", [b.node("Sub", [cos, b.scalar(1, dt)]), inside])
            state = total([state, change, moved])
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
