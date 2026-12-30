"""OpenQASM: take circuits to quantum hardware and other simulators, and read them back.

::

    text = qc.to_qasm(x=x0, w=weights)       # OpenQASM 2.0 with these parameter values
    text = qc.to_qasm(version=3)             # OpenQASM 3 with the parameters as `input float` values
    qc = ax.quantum.qasm.loads(text)         # OpenQASM 2.0

Qubit ``i`` is ``q[i]``. Tools that print bit strings with qubit 0 on the right (Qiskit does) show them
reversed compared with :meth:`.Circuit.counts`.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Optional

import numpy as np

from ._program import CHANNELS, CircuitError
from .circuit import Circuit

__all__ = ["dumps", "loads"]

#: gates with the same name in qelib1.inc / stdgates.inc
_SAME = {"id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "cx", "cy", "cz", "ch", "swap",
         "ccx", "cswap", "crz"}
#: gates written with others
_EXPAND = {
    "sxdg": [("s", 0), ("h", 0), ("s", 0)], "ccz": [("h", 2), ("ccx", 0, 1, 2), ("h", 2)],
    "iswap": [("s", 0), ("s", 1), ("h", 0), ("cx", 0, 1), ("cx", 1, 0), ("h", 1)],
    "iswapdg": [("h", 1), ("cx", 1, 0), ("cx", 0, 1), ("h", 0), ("sdg", 0), ("sdg", 1)],
}
_FROM_Z = {"X": [("h",)], "Y": [("h",), ("s",)], "Z": []}
_TO_Z = {"X": [("h",)], "Y": [("sdg",), ("h",)], "Z": []}


def _pauli_words(op: Any) -> list:
    """A Pauli rotation as commuting ones without controls: ``[(share of the angle, qubits, word)]``.

    A control is ``(1 +- Z) / 2``, so each one doubles the number of words (the word without letters is a
    global phase and is left out).
    """
    word = op.word or op.name[1:].upper()
    if sum(f in "01" for f in word) > 10:
        raise CircuitError(f"a gate with {sum(f in '01' for f in word)} controls would need more than a thousand "
                           "rotations in OpenQASM: at most 10 can be exported")
    out: list = [(1.0, (), "")]
    for q, f in zip(op.wires, word):
        if f in "XYZ":
            out = [(c, w + (q,), p + f) for c, w, p in out]
        else:
            sign = 1 if f == "0" else -1
            out = [(c * s, w + e, p + z) for c, w, p in out for s, e, z in ((0.5, (), ""), (0.5 * sign, (q,), "Z"))]
    return [t for t in out if t[1]]


def _zyz(m: np.ndarray) -> tuple:
    """``(theta, phi, lam)`` with ``m`` equal to ``u3(theta, phi, lam)`` up to a global phase."""
    theta = 2 * math.atan2(abs(m[1, 0]), abs(m[0, 0]))
    if abs(m[0, 0]) < 1e-12:
        return theta, float(np.angle(m[1, 0]) - np.angle(-m[0, 1])), 0.0
    if abs(m[1, 0]) < 1e-12:
        return theta, float(np.angle(m[1, 1]) - np.angle(m[0, 0])), 0.0
    return theta, float(np.angle(m[1, 0] / m[0, 0])), float(np.angle(-m[0, 1] / m[0, 0]))


def dumps(circuit: Circuit, version: int = 2, measure: bool = True, **params: Any) -> str:
    """OpenQASM ``version`` 2 or 3. Version 2 needs a value for every parameter; version 3 declares those
    without one as ``input float``. ``measure`` adds a final measurement of every qubit."""
    if version not in (2, 3):
        raise CircuitError(f"OpenQASM version is 2 or 3, got {version}")
    values = {}
    for name, v in params.items():
        if name not in circuit.params:
            raise CircuitError(f"the circuit has no parameter {name!r}")
        a = np.asarray(v.numpy() if hasattr(v, "numpy") else v, dtype=np.float64)
        if a.shape != circuit.params[name]:
            raise CircuitError(f"parameter {name!r} has shape {circuit.params[name]}, got {a.shape} "
                               "(QASM is one circuit: no batch)")
        values[name] = a.reshape(-1)
    free = [k for k in circuit.params if k not in values]
    if free and version == 2:
        raise CircuitError(f"OpenQASM 2 has no parameters: give values for {free}, or use version=3")
    n = circuit.n_qubits
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";'] if version == 2 else ["OPENQASM 3.0;", 'include "stdgates.inc";']
    for name in free:
        size = int(np.prod(circuit.params[name], dtype=np.int64))
        lines += [f"input float[64] {name}_{i};" for i in range(size)]
    lines += [f"qreg q[{n}];", f"creg c[{n}];"] if version == 2 else [f"qubit[{n}] q;", f"bit[{n}] c;"]

    def angle(a: Any, scale: float = 1.0) -> str:
        const, parts = 0.0, []
        for key, c in a.terms.items():
            names = []
            for name, _, i in key:
                if name in values:
                    c = c * values[name][i]
                else:
                    names.append(f"{name}_{i}")
            if names:
                parts.append("*".join([repr(float(c * scale))] + names))
            else:
                const += c
        if const or not parts:
            parts.append(repr(float(const * scale)))
        return " + ".join(parts)

    def emit(name: str, wires: Any, arg: Optional[str] = None) -> None:
        lines.append(f"{name}{f'({arg})' if arg is not None else ''} {', '.join(f'q[{w}]' for w in wires)};")

    phase, cphase = ("u1", "cu1") if version == 2 else ("p", "cp")
    for op in circuit._ops:
        w = op.wires
        if op.name in CHANNELS:
            raise CircuitError(f"OpenQASM has no noise channels ({op.name}): export the circuit without them")
        if op.name == "sx" and version == 2:  # not in every qelib1.inc
            for g in ("sdg", "h", "sdg"):
                emit(g, w)
        elif op.name in _SAME:
            emit(op.name, w, angle(op.angle) if op.angle is not None else None)
        elif op.name in _EXPAND:
            for g, *at in _EXPAND[op.name]:
                emit(g, [w[i] for i in at])
        elif op.name == "p":
            emit(phase, w, angle(op.angle))
        elif op.name == "cp":
            emit(cphase, w, angle(op.angle))
        elif op.name in ("crx", "cry"):  # A rz/ry(a/2) A^dagger with the sign flipped by the control
            if op.name == "crx":
                emit("h", (w[1],))
                emit("crz", w, angle(op.angle))
                emit("h", (w[1],))
            else:
                emit("ry", (w[1],), angle(op.angle, 0.5))
                emit("cx", w)
                emit("ry", (w[1],), angle(op.angle, -0.5))
                emit("cx", w)
        elif op.name in ("rxx", "ryy", "rzz", "pauli"):
            for part, wires, word in _pauli_words(op):  # basis change, parity, rotation, and back
                for q, p in zip(wires, word):
                    for (g,) in _TO_Z[p]:
                        emit(g, (q,))
                for pair in zip(wires, wires[1:]):
                    emit("cx", pair)
                emit("rz", wires[-1:], angle(op.angle, part))
                for pair in reversed(list(zip(wires, wires[1:]))):
                    emit("cx", pair)
                for q, p in zip(wires, word):
                    for (g,) in _FROM_Z[p]:
                        emit(g, (q,))
        elif op.name == "unitary" and len(w) == 1:
            from .circuit import _matrix_data

            args = ",".join(repr(float(v)) for v in _zyz(_matrix_data(op.data)))
            emit("u3" if version == 2 else "U", w, args)
        else:
            raise CircuitError(f"{op.name} on {len(w)} qubits has no OpenQASM form: build it from named gates")
    if measure:
        lines.append("measure q -> c;" if version == 2 else "c = measure q;")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# reading OpenQASM 2.0
# --------------------------------------------------------------------------- #
_FUNCTIONS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "ln": math.log, "sqrt": math.sqrt}
_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _number(text: str) -> float:
    """A constant arithmetic expression (``pi/2``), without evaluating it as Python code."""
    def value(node: Any) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -value(node.operand) if isinstance(node.op, ast.USub) else value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return math.pow(value(node.left), value(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS \
                and len(node.args) == 1 and not node.keywords:
            return _FUNCTIONS[node.func.id](value(node.args[0]))
        raise ValueError
    try:
        return value(ast.parse(text.strip().replace("^", "**"), mode="eval").body)
    except (ValueError, SyntaxError, ArithmeticError, RecursionError, MemoryError):
        raise CircuitError(f"cannot read the angle {text!r}") from None


def _split_args(text: str) -> list:
    out, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c == "(") - (c == ")")
        if c == "," and depth == 0:
            out.append(text[start:i])
            start = i + 1
    return out + [text[start:]] if text.strip() else []


def loads(text: str) -> Circuit:
    """Read OpenQASM 2.0: registers, the ``qelib1.inc`` gates, ``barrier`` and final measurements.

    Several quantum registers become consecutive qubits. Custom ``gate`` definitions, ``if``, ``reset``
    and gates after a measurement raise :class:`~axyvora.quantum.CircuitError`.
    """
    source = re.sub(r"//[^\n]*", "", text)
    if not re.match(r"\s*OPENQASM\s+2(\.0)?\s*;", source):
        raise CircuitError("only OpenQASM 2.0 can be read (the file must start with `OPENQASM 2.0;`)")
    registers: dict = {}
    circuit: Optional[Circuit] = None
    measured: set = set()
    pending = [s.strip() for s in source.split(";")[1:] if s.strip()]
    for st in pending:
        m = re.fullmatch(r"qreg\s+([a-zA-Z_]\w*)\s*\[\s*(\d+)\s*\]", st)
        if m:
            if m.group(1) in registers or not int(m.group(2)):
                raise CircuitError(f"invalid register: {st!r}")
            registers[m.group(1)] = (sum(s for _, s in registers.values()), int(m.group(2)))
    if not registers:
        raise CircuitError("the program declares no qubits (qreg)")
    circuit = Circuit(sum(s for _, s in registers.values()))

    def qubits(arg: str) -> tuple:
        m = re.fullmatch(r"([a-zA-Z_]\w*)\s*(?:\[\s*(\d+)\s*\])?", arg.strip())
        if m is None or m.group(1) not in registers:
            raise CircuitError(f"unknown qubit {arg.strip()!r}")
        first, size = registers[m.group(1)]
        if m.group(2) is None:
            return tuple(range(first, first + size)), True
        if int(m.group(2)) >= size:
            raise CircuitError(f"{arg.strip()} is outside its register of {size}")
        return (first + int(m.group(2)),), False

    for st in pending:
        if re.match(r"(include|qreg|creg|barrier)\b", st):
            continue
        m = re.fullmatch(r"measure\s+(.+?)\s*->\s*.+", st)
        if m:
            measured.update(qubits(m.group(1))[0])
            continue
        if re.match(r"(gate|opaque|if|reset)\b", st) or "{" in st or "}" in st:
            raise CircuitError(f"not supported: {st.split()[0]!r} (named gates and final measurements only)")
        m = re.fullmatch(r"([a-zA-Z_]\w*)\s*(?:\((.*)\))?\s*([^()]*)", st, flags=re.S)
        if m is None:
            raise CircuitError(f"cannot read {st!r}")
        name, args = m.group(1), [_number(a) for a in _split_args(m.group(2) or "")]
        targets = [qubits(a) for a in m.group(3).split(",")]
        size = max(len(q) for q, whole in targets)
        if any(whole and len(q) != size for q, whole in targets):
            raise CircuitError(f"{st!r}: registers of different sizes")
        for i in range(size):  # a register as an argument applies the gate to each of its qubits
            wires = [q[i] if whole else q[0] for q, whole in targets]
            if measured & set(wires):
                raise CircuitError(f"{st!r}: gates after a measurement are not supported")
            _add(circuit, name, args, wires, st)
    return circuit


_LOAD = {  # name: (angles, qubits, function)
    "u3": (3, 1, lambda c, a, q: c.u(*a, *q)), "u": (3, 1, lambda c, a, q: c.u(*a, *q)),
    "U": (3, 1, lambda c, a, q: c.u(*a, *q)), "CX": (0, 2, lambda c, a, q: c.cx(*q)),
    "u2": (2, 1, lambda c, a, q: c.u(math.pi / 2, *a, *q)), "u1": (1, 1, lambda c, a, q: c.p(*a, *q)),
    "cu1": (1, 2, lambda c, a, q: c.cp(*a, *q)), "sxdg": (0, 1, lambda c, a, q: c._add("sxdg", q)),
    "id": (0, 1, lambda c, a, q: c._add("id", q)),
}
_LOAD.update({g: (0, k, lambda c, a, q, g=g: getattr(c, g)(*q)) for g, k in
              {"x": 1, "y": 1, "z": 1, "h": 1, "s": 1, "sdg": 1, "t": 1, "tdg": 1, "sx": 1, "cx": 2, "cy": 2, "cz": 2,
               "ch": 2, "swap": 2, "ccx": 3, "cswap": 3}.items()})
_LOAD.update({g: (1, k, lambda c, a, q, g=g: getattr(c, g)(*a, *q)) for g, k in
              {"rx": 1, "ry": 1, "rz": 1, "p": 1, "crx": 2, "cry": 2, "crz": 2, "cp": 2, "rxx": 2, "ryy": 2,
               "rzz": 2}.items()})


def _add(circuit: Circuit, name: str, args: list, wires: list, statement: str) -> None:
    if name not in _LOAD:
        raise CircuitError(f"unknown gate {name!r} in {statement!r}")
    n_args, n_wires, build = _LOAD[name]
    if len(args) != n_args or len(wires) != n_wires:
        raise CircuitError(f"{statement!r}: {name} takes {n_args} angles and {n_wires} qubits")
    build(circuit, args, wires)
