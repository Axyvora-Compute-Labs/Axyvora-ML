"""Exact simulation of programs on NumPy arrays, with adjoint gradients.

States are complex arrays ``(dim, batch)``: ``dim`` is ``2**n`` amplitudes, or for programs with noise
channels the ``4**n`` entries of the density matrix (rows as qubits ``0..n-1``, columns as ``n..2n-1``).
The batch comes last, so that every kernel works on contiguous runs.

Two engines give the same results and check each other in the tests:

* :class:`LayerEngine` (few qubits) merges gates. Between two groups of commuting rotations everything
  is one constant matrix, and a group of rotations is one elementwise product with
  ``exp(-i * W @ angles)``, so a whole layer costs a handful of NumPy calls.
* :class:`BlockEngine` (any size) splits the circuit into blocks of gates on a few qubits. A LayerEngine
  computes the matrix of each block, for all blocks with the same gates at once, and one matrix product
  applies it to the state. Gates on many qubits are applied in place, on strided views.

Gradients use the adjoint method: one reverse sweep gives the derivative with respect to every angle, for
any number of outputs, at a small multiple of the cost of the forward run.
"""

from __future__ import annotations

import functools
import math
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

#: largest state (amplitudes) :class:`LayerEngine` handles alone: its matrices have ``dim**2`` entries
LAYER_DIM = 1 << 8
#: bound on the total entries of one LayerEngine's matrices (128 MiB in complex64)
LAYER_ENTRIES = 1 << 24
#: amplitudes simulated at once: larger batches run in pieces that stay in the CPU's cache
CHUNK = 1 << 17
#: bytes of intermediate results a forward run may keep for its reverse sweep, which else computes them again
KEEP = 1 << 27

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


def _is_real(st: _Step) -> bool:
    """Whether a gate has a real matrix: a rotation has one if its generator contains an odd number of Y."""
    return sum(f == "Y" for f in st.factors.values()) % 2 == 1 if st.matrix is None else not np.any(st.matrix.imag)


def block_qubits(n: int, density: bool) -> int:
    """Qubits per block: the matrix of a block should have fewer entries than the state."""
    if density:
        return 2 if n < 9 else 3
    return 4 if n < 14 else 5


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


class LayerEngine(_Engine):
    """Whole layers at a time: ``state = M_L D_L ... M_1 D_1 M_0 |start>`` with diagonal ``D_l(angles)``."""

    def __init__(self, program: Program, cdtype: np.dtype) -> None:
        super().__init__(program, cdtype)
        steps = _steps(program)
        self.channels = any(st.channel for st in steps)
        bases, rotations, constants = self._schedule(steps)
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
        flat = a.reshape(len(a), -1)
        if m.dtype.kind == "f":
            out = ((m.T if adjoint else m) @ flat.view(m.dtype)).view(a.dtype)
        else:
            out = (m.conj().T if adjoint else m) @ flat
        return out.reshape(a.shape)

    def _phases(self, theta: np.ndarray, layer: tuple) -> np.ndarray:
        slots, w = layer
        angles = theta[slots]
        phi = (w @ angles.reshape(len(slots), -1)).reshape((self.dim, 1) + angles.shape[1:])
        out = np.empty(phi.shape, dtype=self.cdtype)
        out.real = np.cos(phi)
        out.imag = -np.sin(phi)
        return out

    def sweep(self, theta: np.ndarray, a: np.ndarray, keep: bool = True) -> tuple:
        """Everything after ``M_0``, for vectors ``(dim, columns, *batch)`` and angles ``(P, *batch)``."""
        tape = []
        for layer, m in zip(self.layers, self.matrices[1:]):
            phases = self._phases(theta, layer)
            a = a * phases
            if keep:
                tape.append((phases, a))
            a = self._apply(m, a)
        return a, tape

    def sweep_back(self, tape: list, lam: np.ndarray) -> tuple:
        """Gradients ``(P, *batch)``, summed over the columns, and ``lam`` before the first rotation."""
        grads = np.zeros((self.n_angles,) + lam.shape[2:], dtype=self.rdtype)
        for (slots, w), m, (phases, state) in zip(reversed(self.layers), reversed(self.matrices), reversed(tape)):
            lam = self._apply(m, lam, adjoint=True)
            overlap = (lam.real * state.imag - lam.imag * state.real).sum(axis=1)  # Im(conj(lam) * state)
            overlap = overlap.reshape(self.dim, -1)
            grads[slots] = (1 if self.density else 2) * (w.T @ overlap).reshape((len(slots),) + lam.shape[2:])
            lam = lam * np.conj(phases)
        return grads, lam

    def block(self, theta: np.ndarray, keep: bool) -> tuple:
        """The matrix of the whole circuit, ``(dim, dim, *batch)``, and the tape of :meth:`sweep`."""
        a = self.matrices[0].astype(self.cdtype).reshape((self.dim, self.dim) + (1,) * (theta.ndim - 1))
        return self.sweep(theta, np.broadcast_to(a, (self.dim, self.dim) + theta.shape[1:]).copy(), keep)

    def forward(self, theta: np.ndarray, amplitudes: Optional[np.ndarray], keep: Optional[float]) -> tuple:
        if amplitudes is None:  # the first column of M_0, the same for the whole batch
            a = np.repeat(self.matrices[0][:, :1].astype(self.cdtype), theta.shape[1], axis=1)
        else:
            a = self._apply(self.matrices[0], self.initial(theta.shape[1], amplitudes))
        fits = keep is not None and 2 * len(self.layers) * a.nbytes <= keep
        a, tape = self.sweep(theta, a[:, None], fits)
        return a[:, 0], tape if fits else None

    def backward(self, theta: np.ndarray, final: np.ndarray, tape: list, lam: np.ndarray, to_start: bool) -> tuple:
        grads, lam = self.sweep_back(tape, lam[:, None])
        return grads, self._apply(self.matrices[0], lam, adjoint=True)[:, 0] if to_start else None


# --------------------------------------------------------------------------- #
# blocks of gates
# --------------------------------------------------------------------------- #
def _blocks(instructions: tuple, limit: int) -> list:
    """Split a circuit into blocks ``(qubits, instructions)`` that give the same circuit one after the other.

    A block has up to ``limit`` qubits, or is one gate on more. Each gate joins a block that needs few
    new qubits for it, if no later block uses its qubits. Gates on one qubit alone wait for the first gate
    that connects it to others.
    """
    blocks: list = []
    last: dict = {}  # qubit -> the last block that uses it
    waiting: dict = {}

    def pack(qubits: Any) -> None:
        alone = [q for q in qubits if q in waiting]
        for i in range(0, len(alone), limit):
            some = alone[i:i + limit]
            last.update({q: len(blocks) for q in some})
            blocks.append((set(some), [ins for q in some for ins in waiting.pop(q)]))

    for ins in instructions:
        qubits = set(ins.wires)
        if len(qubits) > limit:
            pack(ins.wires)
            last.update({q: len(blocks) for q in qubits})
            blocks.append((qubits, [ins]))
            continue
        after = max(last.get(q, 0) for q in qubits)
        if len(qubits) == 1 and (ins.wires[0] not in last or len(blocks[after][0]) > limit):
            waiting.setdefault(ins.wires[0], []).append(ins)
            continue
        found = [(len(qubits - have), i) for i, (have, _) in enumerate(blocks[after:], after)
                 if len(qubits | have) <= limit]
        at = min(found)[1] if found else len(blocks)
        if not found:
            blocks.append((set(), []))
        blocks[at][0].update(qubits)
        for q in ins.wires:
            blocks[at][1].extend(waiting.pop(q, ()))
            last[q] = at
        blocks[at][1].append(ins)
    pack(sorted(waiting))
    return blocks


def _regroup(order: list, target: list) -> tuple:
    """``(shape, axes)``: ``a.reshape(shape).transpose(axes)`` reorders the qubits of ``a``, whose first axis
    is the batch and whose index bits are the qubits in ``order``. Qubits that stay neighbours share an axis."""
    at = {q: i for i, q in enumerate(order)}
    runs: list = []
    for q in target:
        if runs and at[runs[-1][-1]] + 1 == at[q]:
            runs[-1].append(q)
        else:
            runs.append([q])
    stored = sorted(range(len(runs)), key=lambda r: at[runs[r][0]])
    axes = [0] * len(runs)
    for i, r in enumerate(stored):
        axes[r] = i + 1
    return (-1,) + tuple(1 << len(runs[r]) for r in stored), (0,) + tuple(axes)


def _indices(axes: list, order: list) -> np.ndarray:
    """Index in an array over the qubits ``axes`` of each index over ``order``; qubits not in ``order`` are 0."""
    bits = np.arange(1 << len(order))
    out = np.zeros_like(bits)
    for i, q in enumerate(reversed(order)):
        out |= (bits >> i & 1) << (len(axes) - 1 - axes.index(q))
    return out


class _Kind(NamedTuple):
    """Blocks with the same gates, up to the names of qubits and angles."""

    engine: LayerEngine
    slots: np.ndarray  #: ``(angles of a block, blocks)``: their columns in the program's angles
    real: bool  #: the matrix is real whatever the angles


class _Op(NamedTuple):
    """One block in the sweep over the state, whose qubits are stored in a different order after each block."""

    kind: Optional[int]  #: None: a gate on many qubits, applied by kernels
    member: int  #: which block of its kind
    size: int  #: rows of the state the block's matrix acts on
    enter: tuple  #: brings the qubits of the block to the front
    leave: tuple  #: the inverse of ``enter``
    index: Any  #: entries of the block's matrix to use, for the order of the qubits before and after
    step: Any = None


class BlockEngine(_Engine):
    """Blocks of gates on a few qubits, each one matrix product with the state.

    States are ``(batch, amplitudes)`` here. A qubit joins the state with its first gate, so the state of
    ``n`` qubits starts small and the first gates cost little.
    """

    def __init__(self, program: Program, cdtype: np.dtype) -> None:
        super().__init__(program, cdtype)
        limit = block_qubits(self.n, self.density)
        kinds: dict = {}
        self._parts: list = []  # (qubits in the order of the block's matrix, kind, member, step)
        for _, instructions in _blocks(program.instructions, limit):
            wires = list(dict.fromkeys(w for ins in instructions for w in ins.wires))
            if len(wires) > limit:
                self._parts.append((wires, None, 0, _steps(program._replace(instructions=tuple(instructions)))[0]))
                continue
            slots, local = [], []
            for ins in instructions:
                local.append(ins._replace(wires=tuple(wires.index(w) for w in ins.wires)))
                if ins.slot is not None:
                    local[-1] = local[-1]._replace(slot=len(slots))
                    slots.append(ins.slot)
            kind, members = kinds.setdefault((len(wires), tuple(local)), (len(kinds), []))
            self._parts.append((wires, kind, len(members), None))
            members.append(slots)
        self.kinds = []
        for (k, local), (_, members) in kinds.items():
            sub = Program("", k, local, len(members[0]), self.density)
            slots = np.array(members, dtype=np.intp).reshape(len(members), -1).T
            self.kinds.append(_Kind(LayerEngine(sub, cdtype), slots, all(map(_is_real, _steps(sub)))))
        self._plans = {False: self._plan(False), True: self._plan(True)}

    @property
    def nbytes(self) -> int:
        indices = sum(op.index.nbytes for plan in self._plans.values() for op in plan[0] if op.index is not None)
        return 1024 * (1 + len(self._parts)) + indices + sum(k.engine.nbytes for k in self.kinds)

    def _plan(self, full: bool) -> tuple:
        """The sweep, starting with all qubits (given amplitudes) or with none (all are ``|0>``)."""
        everything = list(range(self.n_axes))
        axes = [w + ([q + self.n for q in w] if self.density else []) for w, *_ in self._parts]
        following: dict = dict.fromkeys(everything, len(axes))  # the next block that uses a qubit
        after = []
        for i in range(len(axes) - 1, -1, -1):
            after.append({q: following[q] for q in axes[i]})
            following.update(dict.fromkeys(axes[i], i))
        after.reverse()
        order, ops = list(everything) if full else [], []
        for mine, (_, kind, member, step), later in zip(axes, self._parts, after):
            if step is not None:  # kernels work on the whole state, qubits in their natural order
                target = [q for q in everything if q in order]
                have = _indices(everything, target)
                ops.append(_Op(None, 0, 1 << len(target), _regroup(order, target), _regroup(target, order),
                               None if len(target) == self.n_axes else have, step))
                order = list(everything)
                continue
            old = [q for q in order if q in mine]
            target = old + [q for q in order if q not in mine]
            out = sorted(mine, key=lambda q: (-later[q], q))  # those needed next are next to the others
            index = _indices(mine, out)[:, None] * (1 << len(mine)) + _indices(mine, old)
            ops.append(_Op(kind, member, 1 << len(old), _regroup(order, target), _regroup(target, order), index))
            order = out + target[len(old):]
        natural = [q for q in everything if q in order]
        have = None if len(natural) == self.n_axes else _indices(everything, natural)
        return ops, _regroup(order, natural), _regroup(natural, order), have

    @staticmethod
    def _move(a: np.ndarray, how: tuple, *shape: int) -> np.ndarray:
        return np.ascontiguousarray(a.reshape(how[0]).transpose(how[1]).reshape((len(a),) + (shape or (-1,))))

    def _matrices(self, theta: np.ndarray, keep: bool) -> list:
        """``(matrices (block, batch or 1, dim * dim), tape)`` of every kind of block."""
        same = (theta == theta[:, :1]).all(axis=1)
        out = []
        for kind in self.kinds:
            angles = theta[kind.slots]
            if same[kind.slots].all():  # the weights of a layer: one matrix for the whole batch
                angles = angles[..., :1]
            u, tape = kind.engine.block(angles, keep)
            u = (u.real if kind.real else u).reshape((-1,) + angles.shape[1:]).transpose(1, 2, 0)
            out.append((np.ascontiguousarray(u), tape))
        return out

    @staticmethod
    def _times(u: np.ndarray, a: np.ndarray) -> np.ndarray:
        return (u @ a.view(u.dtype)).view(a.dtype) if u.dtype.kind == "f" else u @ a

    def _by_kernels(self, kernels: list, a: np.ndarray, *angle: Any) -> np.ndarray:
        """Apply kernels, which want the batch last, to ``(batch, amplitudes)``."""
        b = a.reshape(-1, 1) if len(a) == 1 else np.ascontiguousarray(a.T)
        for k in kernels:
            k(b, *angle)
        return a if len(a) == 1 else np.ascontiguousarray(b.T)

    def _wide(self, step: _Step, a: np.ndarray, theta: np.ndarray, inverse: bool) -> np.ndarray:
        if step.slot is None:
            return self._by_kernels(self._kernels(step, inverse), a)
        return self._by_kernels(self._rotations(step), a, -theta[step.slot] if inverse else theta[step.slot])

    def _whole(self, a: np.ndarray, have: Optional[np.ndarray]) -> np.ndarray:
        """Add the qubits that have been ``|0>`` so far."""
        if have is None:
            return a
        out = np.zeros((len(a), self.dim), dtype=a.dtype)
        out[:, have] = a
        return out

    def _has_channel(self, op: _Op) -> bool:
        return op.step.channel if op.kind is None else self.kinds[op.kind].engine.channels

    def forward(self, theta: np.ndarray, amplitudes: Optional[np.ndarray], keep: Optional[float]) -> tuple:
        batch = theta.shape[1]
        ops, finish, _, have = self._plans[amplitudes is not None]
        if amplitudes is None:
            a = np.ones((batch, 1), dtype=self.cdtype)
        else:
            a = np.ascontiguousarray(self.initial(batch, amplitudes).T)
        matrices = self._matrices(theta, keep is not None)
        store = [False] * len(ops)  # the states before these blocks
        if keep is not None:
            small = sum(u.nbytes + sum(p.nbytes + v.nbytes for p, v in tape) for u, tape in matrices)
            state = batch * self.dim * self.cdtype.itemsize
            channels = [self._has_channel(op) for op in ops]  # they cannot be undone
            if small + sum(channels) * state > keep:
                keep = None
            elif small + len(ops) * state <= min(keep, KEEP):
                store = [True] * len(ops)
            else:
                store = channels
        states = []
        for op, wanted in zip(ops, store):
            a = self._move(a, op.enter, op.size, -1)
            states.append(a if wanted else None)
            if op.kind is None:
                a = self._whole(a.reshape(batch, -1), op.index)
                a = self._wide(op.step, a.copy() if op.index is None else a, theta, False)
            else:
                a = self._times(matrices[op.kind][0][op.member][:, op.index], a)
        a = self._whole(self._move(a.reshape(batch, -1), finish), have)
        return np.ascontiguousarray(a.T), None if keep is None else (matrices, states)

    def backward(self, theta: np.ndarray, final: np.ndarray, tape: tuple, lam: np.ndarray, to_start: bool) -> tuple:
        batch = theta.shape[1]
        grads = np.zeros_like(theta)
        matrices, states = tape
        ops, _, start, have = self._plans[to_start]
        first = 0 if to_start else next((i for i, op in enumerate(ops) if self._has_angles(op)), len(ops))

        def begin(a: np.ndarray) -> np.ndarray:
            a = np.ascontiguousarray(a.T)
            return self._move(a if have is None else a[:, have], start)

        lam = begin(lam)
        state = begin(final) if any(s is None for s in states[first:]) else None
        wanted = [np.zeros((k.slots.shape[1], batch, k.engine.dim ** 2), dtype=self.cdtype) if len(k.slots) else None
                  for k in self.kinds]
        for op, before in zip(reversed(ops[first:]), reversed(states[first:])):
            if op.kind is None:
                lam, before = self._wide_back(op, theta, lam, state, before, grads)
            else:
                u = matrices[op.kind][0][op.member][:, op.index].conj().swapaxes(1, 2)
                rows = u.shape[2]
                if before is None:
                    before = self._times(np.ascontiguousarray(u), state.reshape(batch, rows, -1))
                lam = lam.reshape(batch, rows, -1)
                if wanted[op.kind] is not None:  # the gradient with respect to the block's matrix
                    wanted[op.kind][op.member][:, op.index] = lam @ before.conj().swapaxes(1, 2)
                lam = self._times(np.ascontiguousarray(u), lam)
            lam = self._move(lam.reshape(batch, -1), op.leave)
            if state is not None:
                state = self._move(before.reshape(batch, -1), op.leave)
        for kind, want, (_, small) in zip(self.kinds, wanted, matrices):
            if want is not None:
                dim = kind.engine.dim
                want = np.ascontiguousarray(want.transpose(2, 0, 1)).reshape((dim, dim) + want.shape[:2])
                grads[kind.slots] = kind.engine.sweep_back(small, want)[0]
        return grads, lam.T if to_start else None

    def _has_angles(self, op: _Op) -> bool:
        return op.step.slot is not None if op.kind is None else len(self.kinds[op.kind].slots) > 0

    def _wide_back(self, op: _Op, theta: np.ndarray, lam: np.ndarray, state: Any, before: Any,
                   grads: np.ndarray) -> tuple:
        step = op.step
        if before is None:
            before = self._wide(step, state.copy(), theta, True)
        else:
            before = self._whole(before.reshape(len(lam), -1), op.index)
        lam = self._wide(step, lam.copy(), theta, True)
        if step.slot is not None:
            both = (np.ascontiguousarray(v.T) for v in (before, lam))  # the generator commutes with the gate
            grads[step.slot] = 2 * self._rotations(step)[0].gradient(*both)  # density: rows and columns, 1 each
        if op.index is not None:
            lam, before = lam[:, op.index], before[:, op.index]
        return lam, before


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
    return BlockEngine(program, np.dtype(cdtype))


# --------------------------------------------------------------------------- #
# entry points: angles (batch, P), results (batch, M)
# --------------------------------------------------------------------------- #
class Run(NamedTuple):
    """A forward run kept for its reverse sweep."""

    engine: _Engine
    pieces: list  #: ``(batch slice, final state, tape)``; the tape is None if it did not fit in ``KEEP`` bytes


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
    pieces: list = []
    parts = _pieces(eng, len(angles))
    room = KEEP // max(1, len(parts)) if keep else None
    for at in parts:
        final, tape = eng.forward(_columns(angles, at, eng.rdtype), _columns(amplitudes, at, eng.rdtype), room)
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
        if tape is None:
            final, tape = eng.forward(theta, amps, math.inf)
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
        out[at] = eng.forward(_columns(angles, at, eng.rdtype), _columns(amplitudes, at, eng.rdtype), None)[0].T
    size = 1 << eng.n
    return out.reshape(-1, size, size) if eng.density else out
