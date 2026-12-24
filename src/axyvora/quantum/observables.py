"""Observables: real combinations of Pauli words, such as ``0.5 * Z(0) @ Z(1) + X(0)``.

::

    from axyvora.quantum import X, Z
    h = -1.0 * Z(0) @ Z(1) - 0.5 * (X(0) + X(1))     # + - * and @ (the operator product)
    h.matrix(2)                                      # dense, for checks
    h.ground_state()                                 # exact energy and state, for small systems
"""

from __future__ import annotations

import functools
import math
import re
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from ._program import MAX_QUBITS, CircuitError, SizedCache

__all__ = ["Observable", "X", "Y", "Z", "I", "pauli"]

#: products of single-qubit Pauli matrices: (a, b) -> (phase, result), result "" for the identity
_PRODUCT = {("X", "X"): (1, ""), ("Y", "Y"): (1, ""), ("Z", "Z"): (1, ""),
            ("X", "Y"): (1j, "Z"), ("Y", "X"): (-1j, "Z"), ("Y", "Z"): (1j, "X"), ("Z", "Y"): (-1j, "X"),
            ("Z", "X"): (1j, "Y"), ("X", "Z"): (-1j, "Y")}


class Observable:
    """A linear combination of Pauli words; build it from :func:`X`, :func:`Y`, :func:`Z` and :func:`I`.

    ``terms`` maps a word, a tuple of ``(qubit, "X" | "Y" | "Z")`` sorted by qubit (empty for the
    identity), to its coefficient. Equal words are merged and zero terms dropped.
    """

    __slots__ = ("terms",)
    __array_ufunc__ = None  # ``np.float64(2) * Z(0)`` defers to __rmul__ instead of looping over the operand

    def __init__(self, terms: Any = ()) -> None:
        merged: dict = {}
        for word, coef in (terms.items() if isinstance(terms, dict) else terms):
            word = tuple(sorted((int(q), str(p)) for q, p in word))
            if len({q for q, _ in word}) != len(word) or any(p not in "XYZ" or q < 0 for q, p in word):
                raise CircuitError(f"invalid Pauli word {word}")
            merged[word] = merged.get(word, 0) + coef
        self.terms = {w: (c.real if isinstance(c, complex) and c.imag == 0 else c)
                      for w, c in sorted(merged.items(), key=lambda t: (len(t[0]), t[0])) if c != 0}

    # -- algebra ------------------------------------------------------------------------------- #
    def __add__(self, other: Any) -> "Observable":
        other = _as_observable(other)
        return NotImplemented if other is None else Observable(list(self.terms.items()) + list(other.terms.items()))

    __radd__ = __add__

    def __neg__(self) -> "Observable":
        return self * -1.0

    def __sub__(self, other: Any) -> "Observable":
        other = _as_observable(other)
        return NotImplemented if other is None else self + (-other)

    def __rsub__(self, other: Any) -> "Observable":
        return (-self) + other

    def __mul__(self, scalar: Any) -> "Observable":
        if isinstance(scalar, Observable) or not _is_number(scalar):
            return NotImplemented  # the operator product is @
        return Observable([(w, c * _number(scalar)) for w, c in self.terms.items()])

    __rmul__ = __mul__

    def __truediv__(self, scalar: Any) -> "Observable":
        return self * (1.0 / _number(scalar)) if _is_number(scalar) else NotImplemented

    def __matmul__(self, other: Any) -> "Observable":
        if not isinstance(other, Observable):
            return NotImplemented
        out = []
        for wa, ca in self.terms.items():
            for wb, cb in other.terms.items():
                word, phase = dict(wa), 1
                for q, p in wb:
                    if q in word:
                        f, r = _PRODUCT[word[q], p]
                        phase *= f
                        if r:
                            word[q] = r
                        else:
                            del word[q]
                    else:
                        word[q] = p
                out.append((tuple(word.items()), ca * cb * phase))
        return Observable(out)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Observable) and self.terms == other.terms

    def __hash__(self) -> int:
        return hash(tuple(self.terms.items()))

    # -- inspection ---------------------------------------------------------------------------- #
    @property
    def wires(self) -> tuple:
        """The qubits it acts on, sorted."""
        return tuple(sorted({q for w in self.terms for q, _ in w}))

    @property
    def is_hermitian(self) -> bool:
        return all(abs(complex(c).imag) <= 1e-12 * max(1.0, abs(c)) for c in self.terms.values())

    def matrix(self, n_qubits: Optional[int] = None) -> np.ndarray:
        """The dense ``2**n`` by ``2**n`` matrix (qubit 0 is the most significant bit)."""
        n = self._size(n_qubits)
        if n > 13:
            raise CircuitError(f"a dense matrix on {n} qubits needs {16 * 4 ** n / 2 ** 30:.0f} GiB; "
                               "use a circuit's expval instead")
        size, k = 1 << n, np.arange(1 << n)
        out = np.zeros((size, size), dtype=np.complex128)
        for word, coef in self.terms.items():
            x, s, phase = _masks(word, n)
            out[k, k ^ x] += coef * phase * _signs(n, s)
        return out

    def ground_state(self, n_qubits: Optional[int] = None) -> tuple:
        """``(energy, state)`` of the smallest eigenvalue, by exact diagonalisation.

        For checking variational results. Up to 10 qubits it diagonalises the dense matrix; beyond
        that it uses SciPy's sparse Lanczos solver.
        """
        n = self._size(n_qubits)
        self._require_hermitian()
        if n <= 10:
            w, v = np.linalg.eigh(self.matrix(n))
            return float(w[0]), v[:, 0]
        try:
            from scipy.sparse.linalg import LinearOperator, eigsh
        except ImportError:
            raise ImportError(f"ground_state on {n} qubits needs SciPy (pip install scipy); without it the "
                              "limit is 10 qubits") from None
        k, parts = np.arange(1 << n), [(_masks(w, n), c) for w, c in self.terms.items()]

        def apply(v: np.ndarray) -> np.ndarray:
            v = v.reshape(-1)
            return sum(c * phase * _signs(n, s) * v[k ^ x] for (x, s, phase), c in parts)

        op = LinearOperator((1 << n, 1 << n), matvec=apply, dtype=np.complex128)
        w, v = eigsh(op, k=1, which="SA", v0=np.random.default_rng(0).normal(size=1 << n))
        return float(w[0]), v[:, 0]

    def _size(self, n_qubits: Optional[int]) -> int:
        need = max(self.wires, default=0) + 1
        n = need if n_qubits is None else int(n_qubits)
        if n < need or n > MAX_QUBITS:
            raise CircuitError(f"the observable acts on qubit {need - 1}, so it needs {need} to {MAX_QUBITS} qubits, "
                               f"got {n}")
        return n

    def _require_hermitian(self) -> None:
        if not self.is_hermitian:
            raise CircuitError(f"{self!r} is not Hermitian: its coefficients must be real "
                               "(products of different Pauli matrices on one qubit are imaginary)")

    def to_text(self) -> str:
        """The form stored in graphs: ``0.5 Z0 Z1 + 1.0 X0``."""
        self._require_hermitian()
        return " + ".join(" ".join([repr(float(complex(c).real))] + [f"{p}{q}" for q, p in w])
                          for w, c in self.terms.items()) or "0.0"

    def __repr__(self) -> str:
        parts = []
        for w, c in self.terms.items():
            word = " @ ".join(f"{p}({q})" for q, p in w) or "I()"
            parts.append(word if c == 1 else f"{c:g} * {word}" if not isinstance(c, complex) else f"{c} * {word}")
        return " + ".join(parts).replace("+ -", "- ") or "0 * I()"


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float, complex, np.number)) or (isinstance(x, np.ndarray) and x.ndim == 0)


def _number(x: Any) -> Any:
    x = complex(x)
    if not (math.isfinite(x.real) and math.isfinite(x.imag)):
        raise CircuitError(f"observable coefficients must be finite, got {x}")
    return x.real if x.imag == 0 else x


def _as_observable(x: Any) -> Optional[Observable]:
    if isinstance(x, Observable):
        return x
    return Observable({(): _number(x)}) if _is_number(x) else None  # a number is that multiple of the identity


def X(qubit: int) -> Observable:
    """Pauli X on ``qubit``."""
    return Observable({((qubit, "X"),): 1.0})


def Y(qubit: int) -> Observable:
    """Pauli Y on ``qubit``."""
    return Observable({((qubit, "Y"),): 1.0})


def Z(qubit: int) -> Observable:
    """Pauli Z on ``qubit``: +1 for ``|0>``, -1 for ``|1>``."""
    return Observable({((qubit, "Z"),): 1.0})


def I(qubit: int = 0) -> Observable:  # noqa: E743 - the standard name
    """The identity (``qubit`` is accepted for symmetry and has no effect)."""
    return Observable({(): 1.0})


def pauli(word: str, wires: Optional[Sequence[int]] = None) -> Observable:
    """A Pauli word from letters: ``pauli("XZ", [0, 2])``, or ``pauli("XIZ")`` for qubits 0, 1, 2."""
    wires = range(len(word)) if wires is None else list(wires)
    if len(wires) != len(word) or any(p not in "IXYZ" for p in word):
        raise CircuitError(f"pauli({word!r}): use the letters I, X, Y, Z, one per qubit")
    return Observable({tuple((q, p) for q, p in zip(wires, word) if p != "I"): 1.0})


# --------------------------------------------------------------------------- #
# bit masks: a word maps |k ^ x> to |k> with amplitude phase * (-1)**parity(k & s)
# --------------------------------------------------------------------------- #
def _masks(word: Iterable, n: int) -> tuple:
    x = s = ys = 0
    for q, p in word:
        bit = 1 << (n - 1 - q)
        if p in "XY":
            x |= bit
        if p in "YZ":
            s |= bit
        ys += p == "Y"
    return x, s, (1, -1j, -1, 1j)[ys % 4]


def _signs(n: int, mask: int) -> np.ndarray:
    """``(-1)**parity(k & mask)`` for every basis state ``k`` (float64, read-only)."""
    return _small_signs(n, mask) if n <= 12 else _make_signs(n, mask)  # large ones are not worth the memory


def _make_signs(n: int, mask: int) -> np.ndarray:
    out = np.ones(1)
    for q in range(n):
        out = np.concatenate([out, -out]) if mask >> q & 1 else np.concatenate([out, out])
    out.flags.writeable = False
    return out


_small_signs = functools.lru_cache(maxsize=256)(_make_signs)

_TERM = re.compile(r"([XYZ])(\d+)")


def _parse_observable(text: str) -> Observable:
    terms = []
    for part in text.split(" + "):  # not "+": a coefficient may be written 1e+16
        tokens = part.split()
        try:
            coef = float(tokens[0])
            words = [_TERM.fullmatch(t) for t in tokens[1:]]
            word = tuple((int(m.group(2)), m.group(1)) for m in words)
        except (IndexError, ValueError, AttributeError):
            raise CircuitError(f"cannot read the observable {text!r}") from None
        terms.append((word, coef))
    return Observable(terms)


class Measurement:
    """What a circuit returns, compiled from its text: ``expval OBS; OBS`` or ``probs WIRES``.

    ``values`` maps final states ``(dim, batch)`` to results ``(outputs, batch)``; ``cotangent`` is the
    reverse direction the gradient starts from: ``lambda`` with ``d(sum(g * values)) = c * Re<lambda, d state>``
    (``c`` = 2 for state vectors, which enter quadratically, and 1 for density matrices).
    """

    #: entries of the sign matrices kept in memory; larger ones are rebuilt in slices at every call
    CACHE_LIMIT = 1 << 21

    def __init__(self, text: str, n: int, density: bool, real: np.dtype) -> None:
        kind, _, rest = text.partition(" ")
        self.n, self.density, self.real = n, density, np.dtype(real)
        self.size = 1 << n
        self.wires: Optional[tuple] = None
        if kind == "probs":
            self.wires = tuple(int(w) for w in rest.split())
            if not self.wires or len(set(self.wires)) != len(self.wires) or max(self.wires) >= n:
                raise CircuitError(f"probs needs distinct qubits below {n}, got {self.wires}")
            self.outputs = 1 << len(self.wires)
            return
        if kind != "expval":
            raise CircuitError(f"unknown measurement {text!r}")
        observables = [_parse_observable(t) for t in rest.split(";")]
        self.outputs = len(observables)
        # terms with the same bit flips share one product of amplitudes: {x: {imaginary?: {output: {s: coef}}}}
        groups: dict = {}
        for m, ob in enumerate(observables):
            ob._size(n)
            for word, coef in ob.terms.items():
                x, s, phase = _masks(word, n)
                row = groups.setdefault((x, phase.imag != 0), {}).setdefault(m, {})
                row[s] = row.get(s, 0.0) + coef * (phase.imag or phase.real)
        self.groups = [(x, imag, sorted(rows.items())) for (x, imag), rows in sorted(groups.items())]
        entries = sum(len(rows) for _, _, rows in self.groups) * self.size
        self._cache: Optional[list] = [self._rows(rows) for _, _, rows in self.groups] \
            if entries <= self.CACHE_LIMIT else None

    @property
    def nbytes(self) -> int:
        cache = getattr(self, "_cache", None) or ()
        return 1024 + sum(rows.nbytes for rows in cache)

    def _rows(self, rows: list) -> np.ndarray:
        """``(rows, 2**n)``: the diagonal of each output's terms, after the bit flips."""
        out = np.empty((len(rows), self.size), dtype=self.real)
        for i, (_, terms) in enumerate(rows):
            out[i] = sum(c * _signs(self.n, s) for s, c in terms.items())
        return out

    def _slices(self) -> Iterable:
        """``(x, imaginary, output indices, diagonals)`` in pieces of bounded size."""
        step = max(1, self.CACHE_LIMIT // self.size)
        for i, (x, imag, rows) in enumerate(self.groups):
            index = [m for m, _ in rows]
            if self._cache is not None:
                yield x, imag, index, self._cache[i]
                continue
            for a in range(0, len(rows), step):
                yield x, imag, index[a:a + step], self._rows(rows[a:a + step])

    def _pairs(self, x: int) -> np.ndarray:
        """Positions of ``rho[k ^ x, k]`` in the flattened density matrix."""
        k = np.arange(self.size)
        return (k ^ x) * self.size + k

    # -- forward ------------------------------------------------------------------------------- #
    def values(self, state: np.ndarray) -> np.ndarray:
        if self.wires is not None:
            return self._marginal(self._probabilities(state))
        out = np.zeros((self.outputs, state.shape[1]), dtype=self.real)
        last, r = None, None
        for x, imag, index, diag in self._slices():
            if x != last:
                last = x
                if x == 0 and not self.density:
                    r = self._probabilities(state)
                else:
                    r = state[self._pairs(x)] if self.density else np.conj(state) * flip(state, self.n, x)
            part = -r.imag if imag else r.real
            out[index] += diag @ part
        return out

    def _probabilities(self, state: np.ndarray) -> np.ndarray:
        if self.density:
            return state[self._pairs(0)].real
        return state.real ** 2 + state.imag ** 2

    def _marginal(self, p: np.ndarray) -> np.ndarray:
        rest = tuple(q for q in range(self.n) if q not in self.wires)
        t = p.reshape((2,) * self.n + (-1,))
        if rest:
            t = t.sum(axis=rest)
        kept = sorted(self.wires)
        order = [kept.index(w) for w in self.wires] + [len(kept)]
        return np.ascontiguousarray(t.transpose(order)).reshape(self.outputs, -1)

    # -- reverse ------------------------------------------------------------------------------- #
    def cotangent(self, state: np.ndarray, g: np.ndarray) -> np.ndarray:
        """``sum_m g[m] * O_m |state>`` (state vectors) or ``sum_m g[m] * O_m`` (density matrices)."""
        out = np.zeros_like(state)
        if self.wires is not None:
            full = self._spread(g)
            if self.density:
                out[self._pairs(0)] = full
            else:
                np.multiply(state, full, out=out)
            return out
        for x, imag, index, diag in self._slices():
            d = diag.T @ g[index]
            if self.density:
                out[self._pairs(x)] += -1j * d if imag else d  # the conjugate of the diagonal
            elif imag:
                out += 1j * d * flip(state, self.n, x)
            else:
                out += d * flip(state, self.n, x)
        return out

    def _spread(self, g: np.ndarray) -> np.ndarray:
        """Each basis state's entry of a tensor over the measured qubits."""
        k, index = np.arange(self.size), 0
        for w in self.wires:
            index = index * 2 + (k >> (self.n - 1 - w) & 1)
        return g[index]


def flip(state: np.ndarray, n: int, x: int) -> np.ndarray:
    """``state[k ^ x]`` along the first axis. Neighbouring flipped qubits reverse one merged axis."""
    if x == 0:
        return state
    shape, index, q = [], [], 0
    while q < n:
        bit, start = x >> (n - 1 - q) & 1, q
        while q < n and (x >> (n - 1 - q) & 1) == bit:
            q += 1
        shape.append(1 << (q - start))
        index.append(slice(None, None, -1) if bit else slice(None))
    return state.reshape(shape + [-1])[tuple(index)].reshape(state.shape)


_MEASUREMENTS = SizedCache(1 << 26)


def measurement(text: str, n: int, density: bool, real: str) -> Measurement:
    """The compiled measurement (cached; it holds no per-call state)."""
    return _MEASUREMENTS.get((text, n, density, real), lambda: Measurement(text, n, density, np.dtype(real)),
                             lambda m: m.nbytes)
