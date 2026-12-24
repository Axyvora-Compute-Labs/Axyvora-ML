"""Text diagrams of circuits."""

from __future__ import annotations

from typing import Any

from ._program import CHANNELS, ROTATIONS

_SYMBOLS = {"cx": "●X", "cy": "●Y", "cz": "●●", "ch": "●H", "swap": "xx", "ccx": "●●X", "ccz": "●●●", "cswap": "●xx"}


def _labels(op: Any) -> list:
    """One symbol per qubit of the gate."""
    if op.name in _SYMBOLS:
        return list(_SYMBOLS[op.name])
    angle = f"({op.angle!r})" if op.angle is not None else ""
    if op.name in CHANNELS:
        return [f"~{op.name}({','.join(f'{v:.3g}' for v in op.data)})~"]
    if op.name in ROTATIONS and ROTATIONS[op.name].factors[0] == "1" and len(op.wires) == 2:
        return ["●", op.name[1:].upper() + angle]
    name = {"sdg": "S†", "tdg": "T†", "sxdg": "SX†", "iswapdg": "ISWAP†"}.get(op.name, op.name.upper())
    if op.word:
        out = [{"1": "●", "0": "○"}.get(p, f"{p}{angle}") for p in op.word]
        if set(op.word) <= {"0", "1"}:
            out[-1] += f"P({op.angle * -0.5!r})"
        return out
    return [name + angle] * len(op.wires)


#: for terminals and files whose encoding lacks these characters (a pipe on Windows, for example)
ASCII = str.maketrans({"─": "-", "│": "|", "┼": "+", "●": "*", "○": "o", "†": "'"})


def draw(circuit: Any) -> str:
    """One line per qubit; vertical bars connect the qubits of a gate."""
    n = circuit.n_qubits
    level = [0] * n
    columns: list = []  # {row: text}; row 2q is qubit q, odd rows are the gaps between qubits
    for op in circuit._ops:
        low, high = min(op.wires), max(op.wires)
        at = max(level[low:high + 1])  # nothing else is drawn across the connecting line
        for q in range(low, high + 1):
            level[q] = at + 1
        while len(columns) <= at:
            columns.append({})
        for r in range(2 * low + 1, 2 * high):
            columns[at][r] = "│"
        for q in range(low + 1, high):
            columns[at][2 * q] = "┼"
        for q, label in zip(op.wires, _labels(op)):
            columns[at][2 * q] = label
    width = len(f"q{n - 1}: ")
    lines = [f"q{r // 2}: ".ljust(width) + "─" if r % 2 == 0 else " " * (width + 1) for r in range(2 * n - 1)]
    for column in columns:
        size = max(len(t) for t in column.values())
        for r in range(2 * n - 1):
            fill = "─" if r % 2 == 0 else " "
            lines[r] += column.get(r, fill).center(size, fill) + fill
    return "\n".join(line.rstrip() for line in lines)
