"""Ready-made circuits and Hamiltonians.

Building blocks add gates to a circuit and return it; ``x`` and ``w`` are :class:`~axyvora.quantum.Param` s::

    x, w = Param("x", 4), Param("w", strongly_entangling_shape(4, layers=2))
    qc = Circuit(4)
    angle_encoding(qc, x)
    strongly_entangling(qc, w)
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Sequence

from ._program import CircuitError
from .circuit import Circuit
from .observables import I, Observable, X, Y, Z

__all__ = ["angle_encoding", "zz_feature_map", "entangle", "real_amplitudes", "strongly_entangling",
           "strongly_entangling_shape", "qft", "grover", "ising", "heisenberg", "maxcut", "hydrogen",
           "trotter"]


# -- encodings and ansaetze -------------------------------------------------------------------------- #
def angle_encoding(qc: Circuit, x: Any, rotation: str = "y") -> Circuit:
    """One rotation per qubit, with the features as angles."""
    if rotation not in ("x", "y", "z"):
        raise CircuitError(f"rotation is 'x', 'y' or 'z', got {rotation!r}")
    if len(x) > qc.n_qubits:
        raise CircuitError(f"{len(x)} features need as many qubits, the circuit has {qc.n_qubits}")
    if rotation == "z":  # rz alone does nothing to |0>
        qc.h(range(len(x)))
    return getattr(qc, "r" + rotation)(x, range(len(x)))


def zz_feature_map(qc: Circuit, x: Any, reps: int = 2) -> Circuit:
    """The feature map of Havlicek et al. (Nature 567, 2019): ``H``, phases ``2 x_i`` and
    ``2 (pi - x_i)(pi - x_j)`` for every pair, repeated."""
    n = len(x)
    if n > qc.n_qubits:
        raise CircuitError(f"{n} features need as many qubits, the circuit has {qc.n_qubits}")
    for _ in range(reps):
        qc.h(range(n))
        for i in range(n):
            qc.p(2 * x[i], i)
        for i in range(n):
            for j in range(i + 1, n):
                qc.cx(i, j).p(2 * (math.pi - x[i]) * (math.pi - x[j]), j).cx(i, j)
    return qc


def entangle(qc: Circuit, pattern: str = "ring", gate: str = "cx", reach: int = 1) -> Circuit:
    """Two-qubit gates between qubits ``reach`` apart: ``linear``, ``ring`` (closed) or ``full`` (all pairs)."""
    n = qc.n_qubits
    if pattern == "full":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    elif pattern == "linear":
        pairs = [(i, i + reach) for i in range(n - reach)]
    elif pattern == "ring":
        pairs = [(i, (i + reach) % n) for i in range(n if n > 2 else n - 1)]
    else:
        raise CircuitError(f"pattern is 'linear', 'ring' or 'full', got {pattern!r}")
    for a, b in pairs:
        getattr(qc, gate)(a, b)
    return qc


def real_amplitudes(qc: Circuit, w: Any, pattern: str = "ring") -> Circuit:
    """``ry`` on every qubit and entangling ``cx`` gates, once per row of ``w`` ``(layers, n_qubits)``."""
    for row in w:
        qc.ry(row, range(qc.n_qubits))
        entangle(qc, pattern)
    return qc


def strongly_entangling_shape(n_qubits: int, layers: int) -> tuple:
    """The shape of the weights of :func:`strongly_entangling`."""
    return layers, n_qubits, 3


def strongly_entangling(qc: Circuit, w: Any) -> Circuit:
    """Layers of any rotation on every qubit and a ring of ``cx`` gates with growing reach
    (Schuld et al., Phys. Rev. A 101, 2020). ``w`` has shape ``(layers, n_qubits, 3)``."""
    n = qc.n_qubits
    for layer, block in enumerate(w):
        for q in range(n):
            qc.rz(block[q, 0], q).ry(block[q, 1], q).rz(block[q, 2], q)
        if n > 1:
            entangle(qc, "ring", reach=layer % (n - 1) + 1)
    return qc


# -- textbook circuits ------------------------------------------------------------------------------- #
def qft(n_qubits: int) -> Circuit:
    """The quantum Fourier transform: ``|j> -> sum_k exp(2 pi i j k / 2**n) |k> / 2**(n/2)``."""
    qc = Circuit(n_qubits)
    for i in range(n_qubits):
        qc.h(i)
        for j in range(i + 1, n_qubits):
            qc.cp(math.pi / 2 ** (j - i), j, i)
    for i in range(n_qubits // 2):
        qc.swap(i, n_qubits - 1 - i)
    return qc


def grover(n_qubits: int, marked: Iterable[str], iterations: Optional[int] = None) -> Circuit:
    """Grover search for the ``marked`` bit strings; the default number of iterations is the best one."""
    qc = Circuit(n_qubits)
    marked = sorted({marked} if isinstance(marked, str) else set(marked))
    if not marked or any(len(m) != n_qubits or set(m) - {"0", "1"} for m in marked):
        raise CircuitError(f"marked holds bit strings of length {n_qubits}, got {marked}")
    if iterations is None:
        iterations = int(math.floor(math.pi / 4 / math.asin(math.sqrt(len(marked) / 2 ** n_qubits))))
    wires = range(n_qubits)
    qc.h(wires)
    for _ in range(iterations):
        for bits in marked:  # the oracle: a minus sign on every marked state
            qc._projector(bits, wires, math.pi)
        qc.h(wires)._projector("0" * n_qubits, wires, math.pi).h(wires)  # reflect about the average
    return qc


# -- Hamiltonians ------------------------------------------------------------------------------------- #
def _sum(terms: Iterable[Observable]) -> Observable:
    return Observable([item for t in terms for item in t.terms.items()])


def _bonds(n: int, periodic: bool) -> list:
    return [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if periodic and n > 2 else [])


def ising(n_qubits: int, j: float = 1.0, field: float = 1.0, periodic: bool = False) -> Observable:
    """Transverse-field Ising chain: ``-j sum Z_i Z_(i+1) - field sum X_i``."""
    return _sum([-j * Z(a) @ Z(b) for a, b in _bonds(n_qubits, periodic)] + [-field * X(i) for i in range(n_qubits)])


def heisenberg(n_qubits: int, j: float = 1.0, periodic: bool = False) -> Observable:
    """Heisenberg chain: ``j sum (X X + Y Y + Z Z)`` over neighbours."""
    return _sum(j * p(a) @ p(b) for a, b in _bonds(n_qubits, periodic) for p in (X, Y, Z))


def maxcut(edges: Sequence[tuple]) -> Observable:
    """The size of a cut, ``sum w (1 - Z_a Z_b) / 2`` over edges ``(a, b)`` or ``(a, b, weight)``."""
    return _sum((e[2] if len(e) > 2 else 1.0) * 0.5 * (I() - Z(e[0]) @ Z(e[1])) for e in edges)


def hydrogen() -> Observable:
    """Molecular hydrogen at 0.735 angstrom in the STO-3G basis on 2 qubits (parity mapping), in hartree.

    Electronic energy only: add the nuclear repulsion, 0.719969 hartree, for the total energy.
    """
    return (-1.0523732 * I() + 0.39793742 * Z(1) - 0.39793742 * Z(0) - 0.0112801 * Z(0) @ Z(1)
            + 0.18093119 * X(0) @ X(1))


def trotter(qc: Circuit, hamiltonian: Observable, time: Any, steps: int = 1, order: int = 2) -> Circuit:
    """Time evolution ``exp(-i H time)``, split into ``steps`` products of one rotation per term of ``H``.

    ``time`` is a number, or a :class:`~axyvora.quantum.Param` to differentiate with respect to it. The error shrinks
    like ``1 / steps`` for ``order=1`` and ``1 / steps**2`` for ``order=2``; there is none when all terms commute.
    A constant in ``H`` only changes the global phase and is left out.
    """
    if order not in (1, 2) or steps < 1:
        raise CircuitError(f"trotter needs order 1 or 2 and steps >= 1, got {order} and {steps}")
    if not hamiltonian.is_hermitian:
        raise CircuitError("the Hamiltonian must be Hermitian: its coefficients must be real")
    if max(hamiltonian.wires, default=0) >= qc.n_qubits:
        raise CircuitError(f"the Hamiltonian acts on qubit {max(hamiltonian.wires)}, the circuit has {qc.n_qubits}")
    terms = [(w, float(complex(c).real)) for w, c in hamiltonian.terms.items() if w]
    # exp(-i c t P) is a rotation by 2 c t; the second order takes half steps forwards, then backwards
    sweep = terms if order == 1 else terms[:-1] + terms[-1:] + terms[-2::-1]
    for _ in range(steps):
        for i, (word, c) in enumerate(sweep):
            whole = order == 1 or i == len(terms) - 1
            qc.pauli_rot(time * ((2.0 if whole else 1.0) * c / steps), "".join(p for _, p in word),
                         [q for q, _ in word])
    return qc
