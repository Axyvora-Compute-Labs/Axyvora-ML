"""Exact simulation of programs on NumPy arrays, with adjoint gradients.

States are complex arrays ``(dim, batch)``: ``dim`` is ``2**n`` amplitudes, or for programs with noise
channels the ``4**n`` entries of the density matrix (rows as qubits ``0..n-1``, columns as ``n..2n-1``).
The batch comes last, so that every kernel works on contiguous runs.

Two engines give the same results and check each other in the tests:

* :class:`LayerEngine` (small states) merges gates. Between two groups of commuting rotations everything
  is one constant matrix, and a group of rotations is one elementwise product with
  ``exp(-i * W @ angles)``, so a whole layer costs a handful of NumPy calls.
* :class:`GateEngine` (any size) applies one gate at a time, in place, on strided views.

Gradients use the adjoint method: one reverse sweep gives the derivative with respect to every angle, for
any number of outputs, at a small multiple of the cost of the forward run and without storing
intermediate state vectors in :class:`GateEngine`.
"""

from __future__ import annotations

import functools
import os
from typing import Any, NamedTuple, Optional

import numpy as np

from ._program import (
    CHANNELS,
    FIXED,
    CircuitError,
    Program,
    SizedCache,
    channel_kraus,
    fixed_matrix,
    parse,
    rotation_spec,
)
from .observables import _signs, measurement

__all__ = ["run", "run_vjp", "final_state", "Run"]

#: largest state (amplitudes) :class:`LayerEngine` handles: its matrices have ``dim**2`` entries
LAYER_DIM = 1 << 8
#: bound on the total entries of one LayerEngine's matrices (128 MiB in complex64)
LAYER_ENTRIES = 1 << 24
#: amplitudes simulated at once: larger batches run in pieces that stay in the CPU's cache
CHUNK = 1 << 17

_H = np.array([[1, 1], [1, -1]]) * np.sqrt(0.5)
#: V with P = V Z V^dagger: the basis in which a rotation about P is diagonal
_BASIS = {"X": _H.astype(np.complex128), "Y": np.diag([1, 1j]) @ _H}


# --------------------------------------------------------------------------- #
# kernels on strided views
# --------------------------------------------------------------------------- #
class MatrixKernel:
    """A constant matrix on some qubits, applied in place. Rows equal to the identity's cost nothing."""

    def __init__(self, matrix: np.ndarray, wires: tuple, n: int) -> None:
        shape, axis, last = [], {}, -1
        for w in sorted(wires):
            if w - last > 1:
                shape.append(1 << (w - last - 1))
            axis[w] = len(shape)
            shape.append(2)
            last = w
        if n - last > 1:
            shape.append(1 << (n - last - 1))
        self.shape = tuple(shape) + (-1,)
        self.real = not np.any(matrix.imag)
        m = matrix.real if self.real else matrix
        k = len(wires)

        def index(i: int) -> tuple:
            out: list = [slice(None)] * len(shape)
            for j, w in enumerate(wires):
                out[axis[w]] = i >> (k - 1 - j) & 1
            return tuple(out)

        self.rows = []
        for i, row in enumerate(m):
            terms = [(j, row[j].item()) for j in np.flatnonzero(row)]
            if terms != [(i, 1.0)]:
                self.rows.append((i, index(i), terms))
        changed = {i for i, _, terms in self.rows if [j for j, _ in terms] != [i]}
        self.sources = {j: (index(j), j in {i for i, _, _ in self.rows})
                        for i, _, terms in self.rows if i in changed for j, _ in terms}

    def __call__(self, a: np.ndarray) -> None:
        v = (a.view(a.real.dtype) if self.real else a).reshape(self.shape)
        src = {j: v[at].copy() if overwritten else v[at] for j, (at, overwritten) in self.sources.items()}
        for i, at, terms in self.rows:
            out = v[at]
            if i not in src and [j for j, _ in terms] == [i]:
                out *= terms[0][1]
                continue
            for t, (j, c) in enumerate(terms):
                if t == 0:
                    np.multiply(src[j], c, out=out) if c != 1 else np.copyto(out, src[j])
                else:
                    out += src[j] * c if c != 1 else src[j]


class RotationKernel:
    """``exp(-i * coef * angle * G)`` in place, with one angle per batch element."""

    def __init__(self, factors: dict, coef: float, n: int, real: np.dtype) -> None:
        # neighbouring qubits with the same factor share one axis; G|k^x> = phase * sign(k) |k>
        shape, select, partner, sign, q = [], [], [], [], 0
        n_y = 0
        while q < n:
            f, start = factors.get(q), q
            while q < n and factors.get(q) == f:
                q += 1
            size = 1 << (q - start)
            shape.append(size)
            if f in ("0", "1"):  # a control: only this part of the state changes
                at = size - 1 if f == "1" else 0
                select.append(at)
                partner.append(at)
                continue
            select.append(slice(None))
            partner.append(slice(None, None, -1) if f in ("X", "Y") else slice(None))
            sign.append(_signs(q - start, size - 1) if f in ("Y", "Z") else None)
            n_y += (q - start) * (f == "Y")
        self.shape, self.select, self.partner = tuple(shape) + (-1,), tuple(select), tuple(partner)
        self.coef = coef
        self.diagonal = not any(f in "XY" for f in factors.values())
        s: Any = np.ones((1,) * (len(sign) + 1))
        for i, v in enumerate(sign):
            if v is not None:
                s = s * v.reshape((1,) * i + (-1,) + (1,) * (len(sign) - i))
        self.phase = (1, -1j, -1, 1j)[n_y % 4]
        self.sign = s.astype(real) if s.size > 1 else 1.0
        self.real = n_y % 2 == 1  # -i * G is a real matrix

    def __call__(self, a: np.ndarray, angle: np.ndarray) -> None:
        phi = self.coef * angle
        c, s = np.cos(phi), np.sin(phi)
        if self.diagonal:
            sub = a.reshape(self.shape)[self.select]
            sub *= c - 1j * (s * self.sign)
            return
        r = a.view(a.real.dtype).reshape(self.shape)[self.select]
        if self.real:
            moved = a.view(a.real.dtype).reshape(self.shape[:-1] + (-1, 2))[self.partner]
            factor = (-1j * self.phase).real * s * self.sign
            moved = (moved * factor[..., None]).reshape(r.shape)
        else:
            moved = a.reshape(self.shape)[self.partner] * (-1j * self.phase * (s * self.sign))
            moved = moved.view(a.real.dtype)
        r *= np.repeat(c, 2)
        r += moved

    def by_constant(self, a: np.ndarray, angle: float) -> None:
        self(a, np.full(a.shape[-1], angle, dtype=a.real.dtype))

    def gradient(self, state: np.ndarray, lam: np.ndarray) -> np.ndarray:
        """``coef * Im <lam| G |state>`` for each batch element."""
        x = np.conj(lam.reshape(self.shape)[self.select])
        x *= state.reshape(self.shape)[self.partner]
        if not np.isscalar(self.sign):
            x *= self.sign
        total = x.reshape(-1, x.shape[-1]).sum(axis=0) * self.phase
        return self.coef * total.imag


# --------------------------------------------------------------------------- #
# engines
# --------------------------------------------------------------------------- #
class _Step(NamedTuple):
    slot: Optional[int]  #: the angle column of a rotation; None for constant steps
    wires: tuple
    factors: dict
    coef: float  #: for a constant rotation, multiplied by its angle
    matrix: Optional[np.ndarray]  #: of a constant step; None if it is a rotation on many qubits
    channel: bool = False


def _steps(program: Program) -> list:
    out = []
    for ins in program.instructions:
        many = len(ins.wires) > 3 and ins.name not in FIXED and ins.name != "unitary"
        if ins.slot is not None or many:  # a matrix would have 4**wires entries
            spec = rotation_spec(ins)
            coef = spec.coef if ins.slot is not None else spec.coef * ins.value
            out.append(_Step(ins.slot, ins.wires, dict(zip(ins.wires, spec.factors)), coef, None))
        elif ins.name in CHANNELS:
            superop = sum(np.kron(k, np.conj(k)) for k in channel_kraus(ins.name, ins.data))
            out.append(_Step(None, ins.wires, {}, 0.0, np.asarray(superop, dtype=np.complex128), True))
        else:
            out.append(_Step(None, ins.wires, {}, 0.0, fixed_matrix(ins)))
    return out


class _Engine:
    def __init__(self, program: Program, cdtype: np.dtype) -> None:
        self.n = program.n_qubits
        self.density = program.noisy
        self.n_axes = 2 * self.n if self.density else self.n  # qubits of the simulated vector
        self.dim = 1 << self.n_axes
        self.n_angles = program.n_angles
        self.cdtype = cdtype
        self.rdtype = np.dtype(np.float32 if cdtype == np.complex64 else np.float64)

    @property
    def nbytes(self) -> int:
        """Memory of the compiled circuit, for the cache."""
        return 1024 * (1 + self.n_angles)

    def _kernels(self, st: _Step, inverse: bool = False) -> list:
        """A constant gate or channel as kernels on the simulated vector."""
        if st.matrix is None:
            angle = -1.0 if inverse else 1.0
            return [functools.partial(k.by_constant, angle=angle) for k in self._rotations(st)]
        matrix = st.matrix.conj().T if inverse else st.matrix
        if st.channel:
            return [MatrixKernel(matrix, st.wires + tuple(w + self.n for w in st.wires), self.n_axes)]
        out = [MatrixKernel(matrix, st.wires, self.n_axes)]
        if self.density:  # rho -> U rho U^dagger
            out.append(MatrixKernel(np.conj(matrix), tuple(w + self.n for w in st.wires), self.n_axes))
        return out

    def _rotations(self, st: _Step) -> list:
        """A rotation as kernels that take the angle."""
        out = [RotationKernel(st.factors, st.coef, self.n_axes, self.rdtype)]
        if self.density:  # the conjugate gate on the columns: Y* = -Y
            sign = -1 if sum(f == "Y" for f in st.factors.values()) % 2 else 1
            columns = {w + self.n: f for w, f in st.factors.items()}
            out.append(RotationKernel(columns, -sign * st.coef, self.n_axes, self.rdtype))
        return out

    def initial(self, batch: int, amplitudes: Optional[np.ndarray]) -> np.ndarray:
        if amplitudes is None:
            a = np.zeros((self.dim, batch), dtype=self.cdtype)
            a[0] = 1
            return a
        if self.density:
            a = (amplitudes[:, None] * amplitudes[None]).reshape(self.dim, -1)
        else:
            a = amplitudes
        return a.astype(self.cdtype)

    def amplitude_gradient(self, lam: np.ndarray, amplitudes: np.ndarray) -> np.ndarray:
        """Derivative with respect to real initial amplitudes, from ``lam`` before the first gate."""
        if not self.density:
            return 2 * lam.real
        size = 1 << self.n
        return 2 * np.einsum("jkb,kb->jb", lam.real.reshape(size, size, -1), amplitudes)


class GateEngine(_Engine):
    """One gate at a time, in place."""

    def __init__(self, program: Program, cdtype: np.dtype) -> None:
        super().__init__(program, cdtype)
        self.steps = []
        for st in _steps(program):
            if st.slot is None:
                self.steps.append((None, self._kernels(st), self._kernels(st, inverse=True), st.channel))
            else:
                self.steps.append((st.slot, self._rotations(st), None, False))
        self.first = next((i for i, st in enumerate(self.steps) if st[0] is not None), len(self.steps))

    def forward(self, theta: np.ndarray, amplitudes: Optional[np.ndarray], keep: bool) -> tuple:
        a = self.initial(theta.shape[1], amplitudes)
        before = []  # states before each channel: channels cannot be undone
        for i, (slot, kernels, _, channel) in enumerate(self.steps):
            if channel and keep and i > self.first:
                before.append(a.copy())
            for k in kernels:
                k(a) if slot is None else k(a, theta[slot])
        return a, before

    def backward(self, theta: np.ndarray, final: np.ndarray, tape: list, lam: np.ndarray, to_start: bool) -> tuple:
        batch = theta.shape[1]
        grads = np.zeros_like(theta)
        both = np.concatenate([final, lam], axis=1)  # undo gates on the state and on lambda together
        state, lam = both[:, :batch], both[:, batch:]
        tape = list(tape)
        for i in range(len(self.steps) - 1, -1 if to_start else self.first - 1, -1):
            slot, kernels, inverse, channel = self.steps[i]
            if slot is None:
                for k in inverse:
                    k(both)
                if channel and i > self.first:
                    state[...] = tape.pop()
                continue
            grads[slot] = 2 * kernels[0].gradient(state, lam)  # with density matrices: rows and columns, 1 each
            back = np.tile(-theta[slot], 2)
            for k in kernels:
                k(both, back)
        return grads, lam


class LayerEngine(_Engine):
    """Whole layers at a time: ``state = M_L D_L ... M_1 D_1 M_0 |start>`` with diagonal ``D_l(angles)``."""

    def __init__(self, program: Program, cdtype: np.dtype) -> None:
        super().__init__(program, cdtype)
        bases, rotations, constants = self._schedule(_steps(program))
        index = np.arange(1 << self.n)
        bit = [(index >> (self.n - 1 - q) & 1).astype(np.float64) for q in range(self.n)]
        self.layers = []
        for layer in rotations:
            w = np.empty((self.dim, len(layer)))
            for j, st in enumerate(layer):
                g = np.full(1 << self.n, st.coef)
                for q, f in st.factors.items():
                    g *= bit[q] if f == "1" else 1 - bit[q] if f == "0" else 1 - 2 * bit[q]
                w[:, j] = (g[:, None] - g[None]).reshape(-1) if self.density else g
            self.layers.append((np.array([st.slot for st in layer], dtype=np.intp), w.astype(self.rdtype)))
        self.matrices = []
        for i, gates in enumerate(constants):
            m = np.eye(self.dim, dtype=np.complex128)
            enter = bases[i - 1] if i else {}  # out of the basis of the rotations before ...
            leave = bases[i] if i < len(bases) else {}  # ... into the basis of those after
            sequence = [_Step(None, (q,), {}, 0.0, _BASIS[b]) for q, b in enter.items() if b != "Z"]
            sequence += gates
            sequence += [_Step(None, (q,), {}, 0.0, _BASIS[b].conj().T) for q, b in leave.items() if b != "Z"]
            for st in sequence:
                for k in self._kernels(st):
                    k(m)
            m[np.abs(m) < 1e-15] = 0  # rounding dust would keep a real matrix from being treated as real
            self.matrices.append(m.real.astype(self.rdtype) if not np.any(m.imag) else m.astype(cdtype))

    @property
    def nbytes(self) -> int:
        return 1024 + sum(m.nbytes for m in self.matrices) + sum(w.nbytes for _, w in self.layers)

    @staticmethod
    def _schedule(steps: list) -> tuple:
        """Put every gate in the earliest layer the gates before it on its qubits allow.

        A layer is a set of rotations that are diagonal in one basis per qubit, then constant gates.
        """
        bases: list = []  # per layer: {qubit: basis of its rotations}
        rotations: list = []
        constants: list = [[]]
        at: dict = {}  # qubit -> (layer it was last used in, whether a constant gate came after the rotations)
        for st in steps:
            if st.slot is None:
                layer = max(at.get(q, (0, True))[0] for q in st.wires)
                constants[layer].append(st)
                at.update({q: (layer, True) for q in st.wires})
                continue
            basis = {q: f if f in "XY" else "Z" for q, f in st.factors.items()}
            layer = 1
            for q, b in basis.items():
                used, closed = at.get(q, (0, True))
                layer = max(layer, used + 1 if closed or bases[used - 1][q] != b else used)
            while len(bases) < layer:
                bases.append({})
                rotations.append([])
                constants.append([])
            bases[layer - 1].update(basis)
            rotations[layer - 1].append(st)
            at.update({q: (layer, False) for q in basis})
        return bases, rotations, constants

    @staticmethod
    def _apply(m: np.ndarray, a: np.ndarray, adjoint: bool = False) -> np.ndarray:
        if m.dtype.kind == "f":
            return ((m.T if adjoint else m) @ a.view(m.dtype)).view(a.dtype)
        return (m.conj().T if adjoint else m) @ a

    def _phases(self, theta: np.ndarray, layer: tuple) -> np.ndarray:
        slots, w = layer
        phi = w @ theta[slots]
        out = np.empty(phi.shape, dtype=self.cdtype)
        out.real = np.cos(phi)
        out.imag = -np.sin(phi)
        return out

    def forward(self, theta: np.ndarray, amplitudes: Optional[np.ndarray], keep: bool) -> tuple:
        if amplitudes is None:  # the first column of M_0, the same for the whole batch
            a = np.repeat(self.matrices[0][:, :1].astype(self.cdtype), theta.shape[1], axis=1)
        else:
            a = self._apply(self.matrices[0], self.initial(theta.shape[1], amplitudes))
        tape = []
        for layer, m in zip(self.layers, self.matrices[1:]):
            phases = self._phases(theta, layer)
            a = a * phases
            if keep:
                tape.append((phases, a))
            a = self._apply(m, a)
        return a, tape

    def backward(self, theta: np.ndarray, final: np.ndarray, tape: list, lam: np.ndarray, to_start: bool) -> tuple:
        grads = np.zeros_like(theta)
        for (slots, w), m, (phases, state) in zip(reversed(self.layers), reversed(self.matrices), reversed(tape)):
            lam = self._apply(m, lam, adjoint=True)
            overlap = lam.real * state.imag - lam.imag * state.real  # Im(conj(lam) * state)
            grads[slots] = (1 if self.density else 2) * (w.T @ overlap)
            lam = lam * np.conj(phases)
        if to_start:
            lam = self._apply(self.matrices[0], lam, adjoint=True)
        return grads, lam


_ENGINES = SizedCache(1 << 27)


def engine(text: str, cdtype: str) -> _Engine:
    """The compiled engine of a program (cached; it holds no per-call state, so threads can share it)."""
    return _ENGINES.get((text, cdtype), lambda: _compile(text, cdtype), lambda e: e.nbytes)


def _compile(text: str, cdtype: str) -> _Engine:
    program = parse(text)
    dim = 1 << (2 * program.n_qubits if program.noisy else program.n_qubits)
    if dim <= LAYER_DIM:
        layers = len(LayerEngine._schedule(_steps(program))[2])
        if layers * dim * dim <= LAYER_ENTRIES:
            return LayerEngine(program, np.dtype(cdtype))
    return GateEngine(program, np.dtype(cdtype))


# --------------------------------------------------------------------------- #
# entry points: angles (batch, P), results (batch, M)
# --------------------------------------------------------------------------- #
class Run(NamedTuple):
    """A forward run kept for its reverse sweep."""

    engine: _Engine
    pieces: list  #: ``(batch slice, final state, tape)``


def _check_memory(program: Program, itemsize: int) -> None:
    n = program.n_qubits * (2 if program.noisy else 1)
    need = itemsize << n
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):  # Windows: let the allocation itself fail
        total = 1 << 36
    if need > total:
        kind = "a density matrix (the circuit has noise channels)" if program.noisy else "a state vector"
        raise CircuitError(f"{kind} of {program.n_qubits} qubits needs {need / 2 ** 30:.0f} GiB, more than this "
                           f"machine's {total / 2 ** 30:.0f} GiB of memory")


def _setup(text: str, angles: np.ndarray, amplitudes: Optional[np.ndarray]) -> tuple:
    program = parse(text)
    if angles.shape[-1] != program.n_angles:
        raise CircuitError(f"the circuit has {program.n_angles} angles, got {angles.shape[-1]}")
    if amplitudes is not None and amplitudes.shape[-1] != 1 << program.n_qubits:
        raise CircuitError(f"{program.n_qubits} qubits have {1 << program.n_qubits} amplitudes, "
                           f"got {amplitudes.shape[-1]}")
    cdtype = "complex128" if angles.dtype == np.float64 else "complex64"
    _check_memory(program, np.dtype(cdtype).itemsize)
    return engine(text, cdtype)


def _pieces(eng: _Engine, batch: int) -> list:
    step = max(1, CHUNK // eng.dim)
    return [slice(i, min(i + step, batch)) for i in range(0, batch, step)]


def _columns(a: Optional[np.ndarray], at: slice, dtype: np.dtype) -> Optional[np.ndarray]:
    return None if a is None else np.ascontiguousarray(a[at].T, dtype=dtype)


def run(text: str, measure: str, angles: np.ndarray, amplitudes: Optional[np.ndarray] = None,
        keep: bool = False) -> tuple:
    """``(results, Run or None)`` of a batch of circuits."""
    eng = _setup(text, angles, amplitudes)
    what = measurement(measure, eng.n, eng.density, eng.rdtype.name)
    out = np.empty((len(angles), what.outputs), dtype=eng.rdtype)
    pieces = []
    for at in _pieces(eng, len(angles)):
        final, tape = eng.forward(_columns(angles, at, eng.rdtype), _columns(amplitudes, at, eng.rdtype), keep)
        out[at] = what.values(final).T
        if keep:
            pieces.append((at, final, tape))
    return out, Run(eng, pieces) if keep else None


def run_vjp(text: str, measure: str, angles: np.ndarray, g: np.ndarray, amplitudes: Optional[np.ndarray] = None,
            kept: Optional[Run] = None) -> np.ndarray:
    """Gradient of ``sum(g * results)``: ``(batch, P)``, with ``2**n`` more columns for the amplitudes."""
    eng = kept.engine if kept is not None else _setup(text, angles, amplitudes)
    what = measurement(measure, eng.n, eng.density, eng.rdtype.name)
    width = eng.n_angles + (0 if amplitudes is None else amplitudes.shape[1])
    out = np.empty((len(angles), width), dtype=eng.rdtype)
    pieces = kept.pieces if kept is not None else ((at, None, None) for at in _pieces(eng, len(angles)))
    for at, final, tape in pieces:
        theta, amps = _columns(angles, at, eng.rdtype), _columns(amplitudes, at, eng.rdtype)
        if final is None:
            final, tape = eng.forward(theta, amps, True)
        lam = what.cotangent(final, _columns(g, at, eng.rdtype))
        grads, lam = eng.backward(theta, final, tape, lam, amps is not None)
        out[at, :eng.n_angles] = grads.T
        if amps is not None:
            out[at, eng.n_angles:] = eng.amplitude_gradient(lam, amps).T
    return out


def final_state(text: str, angles: np.ndarray, amplitudes: Optional[np.ndarray] = None) -> np.ndarray:
    """Final state vectors ``(batch, 2**n)``, or density matrices ``(batch, 2**n, 2**n)`` with noise."""
    eng = _setup(text, angles, amplitudes)
    out = np.empty((len(angles), eng.dim), dtype=eng.cdtype)
    for at in _pieces(eng, len(angles)):
        out[at] = eng.forward(_columns(angles, at, eng.rdtype), _columns(amplitudes, at, eng.rdtype), False)[0].T
    size = 1 << eng.n
    return out.reshape(-1, size, size) if eng.density else out
