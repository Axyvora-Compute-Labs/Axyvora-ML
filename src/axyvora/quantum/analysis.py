"""Look into quantum states: parts of a state, entanglement, fidelity, and classical shadows of a circuit."""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np

from .._state import RNG
from ._program import CircuitError
from .circuit import Circuit
from .observables import Observable

__all__ = ["reduced_density_matrix", "entanglement_entropy", "purity", "fidelity", "classical_shadow",
           "ClassicalShadow"]


def _state(state: Any) -> tuple:
    a = np.asarray(state, dtype=np.complex128)
    n = int(np.log2(a.shape[0])) if a.ndim in (1, 2) and a.shape[0] else 0
    if a.ndim not in (1, 2) or n < 1 or a.shape != (1 << n,) * a.ndim:
        raise CircuitError(f"a state is a vector of 2**n amplitudes or a 2**n by 2**n density matrix, got {a.shape}")
    if not np.isclose((np.vdot(a, a) if a.ndim == 1 else np.trace(a)).real, 1, atol=1e-6):
        raise CircuitError("the state is not normalised")
    return a, n


def reduced_density_matrix(state: Any, wires: Sequence[int]) -> np.ndarray:
    """The state of the qubits ``wires`` alone, in that order: the partial trace over all others.

    ``state`` is what :meth:`.Circuit.state` returns for one circuit, with or without noise.
    """
    a, n = _state(state)
    wires = [int(w) for w in wires]
    if not wires or len(set(wires)) != len(wires) or not all(0 <= w < n for w in wires):
        raise CircuitError(f"wires must be different qubits from 0 to {n - 1}, got {wires}")
    rest, k = [q for q in range(n) if q not in wires], 1 << len(wires)
    if a.ndim == 1:
        m = a.reshape((2,) * n).transpose(wires + rest).reshape(k, -1)
        return m @ m.conj().T
    order = wires + rest
    m = a.reshape((2,) * (2 * n)).transpose(order + [n + q for q in order]).reshape(k, 1 << len(rest), k, -1)
    return np.einsum("aibi->ab", m)


def entanglement_entropy(state: Any, wires: Sequence[int]) -> float:
    """The von Neumann entropy, in bits, of the qubits ``wires``.

    For a pure state it measures their entanglement with the other qubits: 0 for none, at most one bit per qubit.
    For a noisy state it also counts the noise.
    """
    p = np.linalg.eigvalsh(reduced_density_matrix(state, wires))
    p = p[p > 1e-15]
    return max(0.0, float(-(p * np.log2(p)).sum()))


def purity(state: Any) -> float:
    """``Tr(rho**2)``: 1 for a pure state, ``1 / 2**n`` for the completely mixed one."""
    a, _ = _state(state)
    return 1.0 if a.ndim == 1 else float((np.abs(a) ** 2).sum())


def fidelity(a: Any, b: Any) -> float:
    """How alike two states are, from 0 to 1: ``|<a|b>|**2``, and Uhlmann's fidelity for density matrices."""
    (x, n), (y, m) = _state(a), _state(b)
    if n != m:
        raise CircuitError(f"the states have {n} and {m} qubits")
    if x.ndim == 2 and y.ndim == 1:
        x, y = y, x
    if x.ndim == 1:
        value = abs(np.vdot(x, y)) ** 2 if y.ndim == 1 else np.vdot(x, y @ x).real
    else:
        w, v = np.linalg.eigh(x)
        root = (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T
        value = np.sqrt(np.clip(np.linalg.eigvalsh(root @ y @ root), 0, None)).sum() ** 2
    return float(min(max(value, 0.0), 1.0))


class ClassicalShadow:
    """Measurements of one circuit in random bases, from which any observable can be estimated afterwards.

    ``bases`` holds 0, 1 or 2 (X, Y, Z) and ``bits`` the outcome, both ``(snapshots, n_qubits)``.
    """

    def __init__(self, bases: np.ndarray, bits: np.ndarray) -> None:
        self.bases, self.bits = bases, bits

    def __len__(self) -> int:
        return len(self.bases)

    def expval(self, observable: Observable, groups: int = 1) -> float:
        """An unbiased estimate of ``<observable>``.

        The error grows with the number of qubits a term acts on (its variance is up to ``3**qubits / snapshots``), not
        with the number of qubits of the circuit. ``groups`` above 1 takes the median of that many means, which
        makes large errors rarer.
        """
        if not observable.is_hermitian:
            raise CircuitError("the observable must be Hermitian")
        if max(observable.wires, default=0) >= self.bases.shape[1]:
            raise CircuitError(f"the observable acts on qubit {max(observable.wires)}, the shadow has "
                               f"{self.bases.shape[1]}")
        if not 1 <= groups <= len(self):
            raise CircuitError(f"groups must be from 1 to {len(self)}, got {groups}")
        each = np.zeros(len(self))
        for word, coef in observable.terms.items():
            wires = [q for q, _ in word]
            match = (self.bases[:, wires] == ["XYZ".index(p) for _, p in word]).all(axis=1)
            sign = 1 - 2 * (self.bits[:, wires].sum(axis=1) % 2)
            each += float(complex(coef).real) * 3.0 ** len(word) * match * sign
        return float(np.median([part.mean() for part in np.array_split(each, groups)]))

    def expvals(self, observables: Iterable[Observable], groups: int = 1) -> np.ndarray:
        """:meth:`expval` of each observable, all from the same measurements."""
        return np.array([self.expval(o, groups) for o in observables])


def classical_shadow(circuit: Circuit, snapshots: int = 1000, seed: Optional[int] = None,
                     **params: Any) -> ClassicalShadow:
    """Measure every qubit of ``circuit`` in a random basis, ``snapshots`` times (Huang, Kueng and Preskill 2020).

    Afterwards :meth:`ClassicalShadow.expval` estimates many observables of few qubits from the same data. On hardware
    this saves runs; in this simulator ``circuit.expval`` gives the exact values.
    """
    if snapshots < 1:
        raise CircuitError(f"snapshots must be at least 1, got {snapshots}")
    rng = RNG.generator if seed is None else np.random.default_rng(seed)
    bases = rng.integers(3, size=(int(snapshots), circuit.n_qubits))
    bits = np.empty_like(bases)
    settings, at = np.unique(bases, axis=0, return_inverse=True)
    at = at.reshape(-1)
    order, counts = np.argsort(at, kind="stable"), np.bincount(at)
    for setting, rows in zip(settings, np.split(order, np.cumsum(counts)[:-1])):
        turned = circuit.copy()
        for q, basis in enumerate(setting):  # rotate X and Y onto Z, which is what is measured
            if basis == 1:
                turned.sdg(q)
            if basis < 2:
                turned.h(q)
        out = turned.sample(len(rows), int(rng.integers(2 ** 63)), **params)
        if out.ndim != 2:
            raise CircuitError("classical_shadow takes one set of parameters, not a batch")
        bits[rows] = out
    return ClassicalShadow(bases, bits)
