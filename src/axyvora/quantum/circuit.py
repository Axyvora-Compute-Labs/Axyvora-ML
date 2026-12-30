"""Building circuits and turning them into differentiable functions."""

from __future__ import annotations

import keyword
import math
from typing import Any, Iterable, Iterator, Optional, Sequence, Union

import numpy as np

from .. import ops as _ops
from .._state import RNG, STATE
from .._tensor import Tensor, as_tensor
from ._ops import Measure
from ._program import CHANNELS, FIXED, MAX_QUBITS, CircuitError, Instruction, format_instruction, parse
from ._simulator import final_state
from .observables import Observable, measurement

__all__ = ["Param", "Angle", "Circuit", "CircuitFunction"]


class Angle:
    """A gate angle: a polynomial in the entries of :class:`Param` s, such as ``2 * w[0] + 1`` or ``x[0] * x[1]``.

    Supports ``+``, ``-``, ``*`` and division by a number. For any other function (``sin``, ``exp``, ...)
    compute the value with ordinary tensor operations and pass it to the circuit as a parameter.
    """

    __slots__ = ("terms",)
    __array_ufunc__ = None

    def __init__(self, terms: dict) -> None:
        self.terms = {k: v for k, v in terms.items() if v != 0 or k == ()}  # {((name, shape, index), ...): coefficient}

    @staticmethod
    def of(x: Any) -> "Angle":
        if isinstance(x, Angle):
            return x
        if isinstance(x, Param):
            return x._scalar()
        if isinstance(x, Tensor):
            raise CircuitError("a circuit holds numbers and Params, not tensors: use a Param and pass the tensor "
                               "when you call the function")
        try:
            value = float(x)
        except (TypeError, ValueError):
            raise CircuitError(f"an angle is a number, a Param entry or an expression of them, got {x!r}") from None
        if not math.isfinite(value):
            raise CircuitError(f"angles must be finite, got {value}")
        return Angle({(): value})

    @property
    def constant(self) -> Optional[float]:
        """The value, if it depends on no parameter."""
        return self.terms.get((), 0.0) if not any(self.terms) else None

    def __add__(self, other: Any) -> "Angle":
        out = dict(self.terms)
        for k, v in Angle.of(other).terms.items():
            out[k] = out.get(k, 0.0) + v
        return Angle(out)

    __radd__ = __add__

    def __neg__(self) -> "Angle":
        return self * -1.0

    def __sub__(self, other: Any) -> "Angle":
        return self + -Angle.of(other)

    def __rsub__(self, other: Any) -> "Angle":
        return -self + other

    def __mul__(self, other: Any) -> "Angle":
        out: dict = {}
        for a, x in self.terms.items():
            for b, y in Angle.of(other).terms.items():
                key = tuple(sorted(a + b))
                out[key] = out.get(key, 0.0) + x * y
        return Angle(out)

    __rmul__ = __mul__

    def __truediv__(self, number: Any) -> "Angle":
        value = Angle.of(number).constant
        if value is None:
            raise CircuitError("angles can be divided by numbers only")
        return self * (1.0 / value)

    def __repr__(self) -> str:
        parts = []
        for key, c in self.terms.items():
            names = "*".join(_entry_name(*ref) for ref in key)
            if not names:
                if c or len(self.terms) == 1:
                    parts.append(f"{c:.3g}")
            else:
                parts.append(names if c == 1 else f"-{names}" if c == -1 else f"{c:.3g}*{names}")
        return " + ".join(parts).replace("+ -", "- ")


def _entry_name(name: str, shape: tuple, index: int) -> str:
    return f"{name}[{','.join(str(int(i)) for i in np.unravel_index(index, shape))}]" if shape else name


#: options of the methods that take the parameters by name
_RESERVED = ("self", "shots", "seed", "version", "measure")


class Param:
    """A named array of circuit parameters: ``w = Param("w", (2, 3))``, then ``w[0, 1]`` in a gate.

    The function made from the circuit takes one tensor per name, of this shape with any batch dimensions
    in front. Whether it holds data or trainable weights is up to the caller.
    """

    __array_ufunc__ = None

    def __init__(self, name: str, shape: Union[int, Sequence[int]] = ()) -> None:
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name) or name in _RESERVED:
            raise CircuitError(f"a parameter name is a Python identifier, no keyword and none of "
                               f"{', '.join(_RESERVED)}; got {name!r}")
        self.name = name
        self.root = (shape,) if isinstance(shape, (int, np.integer)) else tuple(int(s) for s in shape)
        if any(s < 1 for s in self.root):
            raise CircuitError(f"parameter {name!r} needs positive sizes, got {self.root}")
        self._index = np.arange(int(np.prod(self.root, dtype=np.int64))).reshape(self.root)

    @property
    def shape(self) -> tuple:
        return self._index.shape

    @property
    def size(self) -> int:
        return self._index.size

    def __getitem__(self, item: Any) -> Any:
        index = self._index[item]
        if np.ndim(index) == 0:
            return self._entry(int(index))
        out = object.__new__(Param)
        out.name, out.root, out._index = self.name, self.root, index
        return out

    def _entry(self, i: int) -> Angle:
        return Angle({((self.name, self.root, i),): 1.0})

    def _scalar(self) -> Angle:
        if self.size != 1:
            raise CircuitError(f"parameter {self.name!r} has shape {self.shape}; index it to get one angle")
        return self._entry(int(self._index.reshape(-1)[0]))

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError(f"parameter {self.name!r} is a scalar")
        return self.shape[0]

    def __iter__(self) -> Iterator:
        return (self[i] for i in range(len(self)))

    def __add__(self, o: Any) -> Angle:
        return self._scalar() + o

    def __sub__(self, o: Any) -> Angle:
        return self._scalar() - o

    def __rsub__(self, o: Any) -> Angle:
        return o - self._scalar()

    def __mul__(self, o: Any) -> Angle:
        return self._scalar() * o

    def __truediv__(self, o: Any) -> Angle:
        return self._scalar() / o

    def __neg__(self) -> Angle:
        return -self._scalar()

    __radd__, __rmul__ = __add__, __mul__

    def __repr__(self) -> str:
        return f"Param({self.name!r}, {self.shape})"


class _Op:
    """One gate as it was added: like an Instruction, with an :class:`Angle` instead of an angle column."""

    __slots__ = ("name", "wires", "angle", "word", "data")

    def __init__(self, name: str, wires: tuple, angle: Optional[Angle] = None, word: str = "",
                 data: tuple = ()) -> None:
        self.name, self.wires, self.angle, self.word, self.data = name, wires, angle, word, data

    def moved(self, wires: Sequence[int]) -> "_Op":
        return _Op(self.name, tuple(wires[w] for w in self.wires), self.angle, self.word, self.data)

    def inverse(self) -> "_Op":
        if self.name in CHANNELS:
            raise CircuitError(f"{self.name} is a noise channel and has no inverse")
        if self.name in FIXED:
            return _Op(FIXED[self.name].inverse, self.wires)
        if self.name == "unitary":
            m = _matrix_data(self.data).conj().T
            return _Op("unitary", self.wires, data=_data(m))
        return _Op(self.name, self.wires, -self.angle, self.word)


def _data(m: np.ndarray) -> tuple:
    return tuple(float(v) for z in m.reshape(-1) for v in (z.real, z.imag))


def _matrix_data(data: tuple) -> np.ndarray:
    flat = np.asarray(data)
    size = math.isqrt(len(flat) // 2)
    return (flat[0::2] + 1j * flat[1::2]).reshape(size, size)


Wires = Union[int, Iterable[int]]


class Circuit:
    """A quantum circuit on ``n_qubits`` qubits, all starting in ``|0>``.

    Gate methods add a gate and return the circuit, so calls can be chained. Angles are numbers, entries
    of a :class:`Param`, or expressions of them. One-qubit gates also take several qubits, with one
    angle for all or a one-dimensional ``Param`` with an entry for each::

        x, w = Param("x", 2), Param("w", 2)
        qc = Circuit(2).ry(x, [0, 1]).cx(0, 1).rz(2 * w[0], 0).rx(w[1], 1)
        f = qc.expval([Z(0), X(0) @ X(1)])
        f(x=data, w=weights)              # (batch, 2) results for (batch, 2) data; differentiable

    Qubit 0 is the leftmost bit of a bit string and the most significant bit of a state's index.
    """

    def __init__(self, n_qubits: int) -> None:
        if not 1 <= int(n_qubits) <= MAX_QUBITS:
            raise CircuitError(f"a circuit has 1 to {MAX_QUBITS} qubits, got {n_qubits}")
        self.n_qubits = int(n_qubits)
        self._ops: list = []
        #: ``{name: shape}`` of the parameters, in the order they first appear
        self.params: dict = {}

    # -- adding gates -------------------------------------------------------------------------- #
    def _add(self, name: str, wires: Sequence[Any], angle: Any = None, word: str = "", data: tuple = ()) -> "Circuit":
        wires = tuple(_wire(w, self.n_qubits) for w in wires)
        if len(set(wires)) != len(wires):
            raise CircuitError(f"{name}: a gate acts on distinct qubits, got {wires}")
        if angle is not None:
            angle = Angle.of(angle)
            for key in angle.terms:
                for ref, shape, _ in key:
                    if self.params.setdefault(ref, shape) != shape:
                        raise CircuitError(f"parameter {ref!r} is used with shapes {self.params[ref]} and {shape}")
        self._ops.append(_Op(name, wires, angle, word, data))
        return self

    def _each(self, name: str, wires: Wires, angle: Any = None, data: tuple = ()) -> "Circuit":
        if isinstance(wires, (int, np.integer)):
            return self._add(name, (wires,), angle, data=data)
        wires = list(wires)
        angles = [angle] * len(wires)
        if isinstance(angle, (Param, np.ndarray, list, tuple)) and np.shape(angle) != ():
            if len(angle) != len(wires) or len(np.shape(angle)) != 1:
                raise CircuitError(f"{name}: {np.shape(angle)} angles for {len(wires)} qubits")
            angles = list(angle)
        for w, a in zip(wires, angles):
            self._add(name, (w,), a, data=data)
        return self

    def x(self, wires: Wires) -> "Circuit":
        """Pauli X (NOT)."""
        return self._each("x", wires)

    def y(self, wires: Wires) -> "Circuit":
        """Pauli Y."""
        return self._each("y", wires)

    def z(self, wires: Wires) -> "Circuit":
        """Pauli Z."""
        return self._each("z", wires)

    def h(self, wires: Wires) -> "Circuit":
        """Hadamard."""
        return self._each("h", wires)

    def s(self, wires: Wires) -> "Circuit":
        """Phase gate ``diag(1, i)``."""
        return self._each("s", wires)

    def sdg(self, wires: Wires) -> "Circuit":
        """Inverse of :meth:`s`."""
        return self._each("sdg", wires)

    def t(self, wires: Wires) -> "Circuit":
        """``diag(1, exp(i pi / 4))``."""
        return self._each("t", wires)

    def tdg(self, wires: Wires) -> "Circuit":
        """Inverse of :meth:`t`."""
        return self._each("tdg", wires)

    def sx(self, wires: Wires) -> "Circuit":
        """Square root of X."""
        return self._each("sx", wires)

    def rx(self, angle: Any, wires: Wires) -> "Circuit":
        """Rotation ``exp(-i angle X / 2)``."""
        return self._each("rx", wires, angle)

    def ry(self, angle: Any, wires: Wires) -> "Circuit":
        """Rotation ``exp(-i angle Y / 2)``."""
        return self._each("ry", wires, angle)

    def rz(self, angle: Any, wires: Wires) -> "Circuit":
        """Rotation ``exp(-i angle Z / 2)``."""
        return self._each("rz", wires, angle)

    def p(self, angle: Any, wires: Wires) -> "Circuit":
        """Phase ``diag(1, exp(i angle))``."""
        return self._each("p", wires, angle)

    def u(self, theta: Any, phi: Any, lam: Any, wire: int) -> "Circuit":
        """Any one-qubit gate, as ``rz(phi) ry(theta) rz(lam)`` (equal to OpenQASM's ``U`` up to a global phase)."""
        return self.rz(lam, wire).ry(theta, wire).rz(phi, wire)

    def cx(self, control: int, target: int) -> "Circuit":
        """Controlled X (CNOT)."""
        return self._add("cx", (control, target))

    def cy(self, control: int, target: int) -> "Circuit":
        """Controlled Y."""
        return self._add("cy", (control, target))

    def cz(self, a: int, b: int) -> "Circuit":
        """Controlled Z (symmetric)."""
        return self._add("cz", (a, b))

    def ch(self, control: int, target: int) -> "Circuit":
        """Controlled Hadamard."""
        return self._add("ch", (control, target))

    def swap(self, a: int, b: int) -> "Circuit":
        """Exchange two qubits."""
        return self._add("swap", (a, b))

    def iswap(self, a: int, b: int) -> "Circuit":
        """Exchange two qubits, with a factor ``i`` when they differ."""
        return self._add("iswap", (a, b))

    def ccx(self, c0: int, c1: int, target: int) -> "Circuit":
        """Toffoli: X controlled by two qubits."""
        return self._add("ccx", (c0, c1, target))

    def ccz(self, a: int, b: int, c: int) -> "Circuit":
        """Z controlled by two qubits (symmetric)."""
        return self._add("ccz", (a, b, c))

    def cswap(self, control: int, a: int, b: int) -> "Circuit":
        """Controlled swap (Fredkin)."""
        return self._add("cswap", (control, a, b))

    def crx(self, angle: Any, control: int, target: int) -> "Circuit":
        """Controlled :meth:`rx`."""
        return self._add("crx", (control, target), angle)

    def cry(self, angle: Any, control: int, target: int) -> "Circuit":
        """Controlled :meth:`ry`."""
        return self._add("cry", (control, target), angle)

    def crz(self, angle: Any, control: int, target: int) -> "Circuit":
        """Controlled :meth:`rz`."""
        return self._add("crz", (control, target), angle)

    def cp(self, angle: Any, a: int, b: int) -> "Circuit":
        """Controlled phase (symmetric)."""
        return self._add("cp", (a, b), angle)

    def rxx(self, angle: Any, a: int, b: int) -> "Circuit":
        """``exp(-i angle X X / 2)``."""
        return self._add("rxx", (a, b), angle)

    def ryy(self, angle: Any, a: int, b: int) -> "Circuit":
        """``exp(-i angle Y Y / 2)``."""
        return self._add("ryy", (a, b), angle)

    def rzz(self, angle: Any, a: int, b: int) -> "Circuit":
        """``exp(-i angle Z Z / 2)``."""
        return self._add("rzz", (a, b), angle)

    def pauli_rot(self, angle: Any, word: str, wires: Sequence[int]) -> "Circuit":
        """``exp(-i angle P / 2)`` for a Pauli word such as ``"XZY"``, one letter per qubit."""
        if len(word) != len(wires) or not word or any(p not in "XYZ" for p in word):
            raise CircuitError(f"pauli_rot: {word!r} needs one letter X, Y or Z for each of the qubits {wires}")
        return self._add("pauli", tuple(wires), angle, word=word)

    def mcp(self, angle: Any, wires: Sequence[int]) -> "Circuit":
        """Phase ``exp(i angle)`` where all ``wires`` are 1: a phase gate with any number of controls (symmetric)."""
        return self._projector("1" * len(tuple(wires)), wires, angle)

    def mcx(self, controls: Sequence[int], target: int) -> "Circuit":
        """X on ``target`` where all ``controls`` are 1."""
        return self.h(target).mcp(math.pi, (*controls, target)).h(target)

    def _projector(self, bits: str, wires: Sequence[int], angle: Any) -> "Circuit":
        """Phase ``exp(i angle)`` where ``wires`` read ``bits``."""
        if not bits:
            raise CircuitError("a controlled phase needs at least one qubit")
        return self._add("pauli", tuple(wires), -2.0 * Angle.of(angle), word=bits)

    def unitary(self, matrix: Any, wires: Wires) -> "Circuit":
        """A constant unitary matrix; the first qubit is the most significant bit of its index."""
        wires = (wires,) if isinstance(wires, (int, np.integer)) else tuple(wires)
        m = np.asarray(matrix, dtype=np.complex128)
        if m.shape != (1 << len(wires),) * 2 or not np.allclose(m @ m.conj().T, np.eye(len(m)), atol=1e-6):
            raise CircuitError(f"unitary on {len(wires)} qubits needs a unitary matrix of size {1 << len(wires)}, "
                               f"got shape {m.shape}")
        return self._add("unitary", wires, data=_data(m))

    def channel(self, name: str, params: Any, wires: Wires) -> "Circuit":
        """A noise channel: ``depolarize``, ``bit_flip``, ``phase_flip``, ``amplitude_damp``, ``phase_damp``
        (one probability) or ``pauli_channel`` (three). The circuit is then simulated with density matrices."""
        if name not in CHANNELS:
            raise CircuitError(f"unknown channel {name!r}; choose from {', '.join(CHANNELS)}")
        data = tuple(float(p) for p in np.atleast_1d(params))
        if len(data) != CHANNELS[name][0] or not all(0 <= p <= 1 for p in data) or sum(data) > 1 + 1e-12:
            raise CircuitError(f"{name} takes {CHANNELS[name][0]} probability value(s), got {data}")
        return self._each(name, wires, data=data)

    # -- combining ----------------------------------------------------------------------------- #
    def copy(self) -> "Circuit":
        out = Circuit(self.n_qubits)
        out._ops, out.params = list(self._ops), dict(self.params)
        return out

    def compose(self, other: "Circuit", wires: Optional[Sequence[int]] = None) -> "Circuit":
        """Append ``other``'s gates; its qubit ``i`` becomes ``wires[i]`` (default: the same numbers)."""
        wires = list(range(other.n_qubits)) if wires is None else list(wires)
        if len(wires) != other.n_qubits:
            raise CircuitError(f"compose: {other.n_qubits} qubits need as many wires, got {len(wires)}")
        for op in list(other._ops):
            op = op.moved(wires)
            self._add(op.name, op.wires, op.angle, op.word, op.data)
        return self

    def inverse(self) -> "Circuit":
        """The circuit that undoes this one."""
        out = Circuit(self.n_qubits)
        out._ops = [op.inverse() for op in reversed(self._ops)]
        out.params = dict(self.params)
        return out

    # -- inspection ---------------------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self._ops)

    @property
    def is_noisy(self) -> bool:
        return any(op.name in CHANNELS for op in self._ops)

    def count_ops(self) -> dict:
        """``{gate name: how many}``."""
        out: dict = {}
        for op in self._ops:
            out[op.name] = out.get(op.name, 0) + 1
        return out

    def depth(self) -> int:
        """Longest chain of gates that share qubits (noise channels not counted)."""
        level = [0] * self.n_qubits
        for op in self._ops:
            if op.name not in CHANNELS:
                top = max(level[w] for w in op.wires) + 1
                for w in op.wires:
                    level[w] = top
        return max(level)

    def draw(self) -> str:
        """The circuit as text, one line per qubit."""
        from ._draw import draw

        return draw(self)

    def __str__(self) -> str:
        return self.draw()

    def __repr__(self) -> str:
        params = ", ".join(f"{k}{list(v)}" for k, v in self.params.items())
        return f"<Circuit: {self.n_qubits} qubits, {len(self)} gates, depth {self.depth()}, params: {params or 'none'}>"

    def to_qasm(self, version: int = 2, **params: Any) -> str:
        """OpenQASM source, to run the circuit on quantum hardware or in another simulator (:mod:`.qasm`)."""
        from .qasm import dumps

        return dumps(self, version=version, **params)

    def _program(self) -> tuple:
        """``(program text, angles of its columns)``."""
        parts, columns = [f"qubits {self.n_qubits}"], []
        for op in self._ops:
            slot = value = None
            if op.angle is not None:
                value = op.angle.constant
                if value is None:
                    slot = len(columns)
                    columns.append(op.angle)
            parts.append(format_instruction(Instruction(op.name, op.wires, slot, value, op.word, op.data)))
        return "; ".join(parts), columns

    # -- running ------------------------------------------------------------------------------- #
    def expval(self, observables: Any, shots: Optional[int] = None, seed: Optional[int] = None,
               initial_state: bool = False) -> "CircuitFunction":
        """Expectation values as a differentiable function of the parameters.

        One observable gives results of the batch's shape; a list adds a last axis. ``shots`` estimates
        each value from that many measurements, as on hardware, instead of computing it exactly; gradients
        are then estimated from shots too, with the parameter-shift rule. ``initial_state=True`` adds a
        parameter ``initial``: ``(..., 2**n)`` real amplitudes to start from, normalised for you.
        """
        single = isinstance(observables, Observable)
        obs = [observables] if single else list(observables)
        if not obs or not all(isinstance(o, Observable) for o in obs):
            raise CircuitError("expval takes an observable such as Z(0) @ Z(1), or a list of them")
        for o in obs:
            o._size(self.n_qubits)
        return CircuitFunction(self, "expval " + "; ".join(o.to_text() for o in obs), single, shots, seed,
                               initial_state)

    def probs(self, wires: Optional[Wires] = None, initial_state: bool = False) -> "CircuitFunction":
        """Probabilities of the ``2**k`` outcomes of measuring ``wires`` (default: all), as a function."""
        wires = range(self.n_qubits) if wires is None else [wires] if isinstance(wires, (int, np.integer)) else wires
        wires = [_wire(w, self.n_qubits) for w in wires]
        return CircuitFunction(self, "probs " + " ".join(map(str, wires)), False, None, None, initial_state)

    def state(self, **params: Any) -> np.ndarray:
        """The final state in complex128: ``(..., 2**n)``, or density matrices ``(..., 2**n, 2**n)`` with noise."""
        f = CircuitFunction(self, "probs 0", False, None, None, False)
        angles = f.angles(**params).numpy().astype(np.float64)
        out = final_state(f.program, angles.reshape(int(np.prod(angles.shape[:-1])), angles.shape[-1]))
        return out.reshape(angles.shape[:-1] + out.shape[1:])

    def sample(self, shots: int = 1024, seed: Optional[int] = None, **params: Any) -> np.ndarray:
        """Measure all qubits ``shots`` times: integers 0 or 1, ``(..., shots, n_qubits)``."""
        shots = _shots(shots)
        p = self.probs()(**params).numpy().astype(np.float64)
        rng = RNG.generator if seed is None else np.random.default_rng(seed)
        flat = p.reshape(-1, p.shape[-1])
        index = np.stack([_draw_outcomes(rng, row, shots) for row in flat]) if len(flat) else np.empty((0, shots), int)
        bits = index[..., None] >> np.arange(self.n_qubits - 1, -1, -1) & 1
        return bits.reshape(p.shape[:-1] + (shots, self.n_qubits))

    def counts(self, shots: int = 1024, seed: Optional[int] = None, **params: Any) -> dict:
        """``{bit string: count}`` of ``shots`` measurements, most frequent first (qubit 0 is the leftmost bit)."""
        bits = self.sample(shots, seed, **params)
        if bits.ndim != 2:
            raise CircuitError("counts takes one set of parameters; use sample for a batch")
        words, n = np.unique(bits, axis=0, return_counts=True)
        rows = [("".join(map(str, w)), int(c)) for w, c in zip(words, n)]
        return dict(sorted(rows, key=lambda r: (-r[1], r[0])))


def _wire(w: Any, n: int) -> int:
    if isinstance(w, (bool, np.bool_)) or not isinstance(w, (int, np.integer)):
        raise CircuitError(f"qubits are integers, got {w!r}")
    if not 0 <= w < n:
        raise CircuitError(f"qubit {w} does not exist: the circuit has qubits 0 to {n - 1}")
    return int(w)


def _shots(shots: Any) -> int:
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots < 1:
        raise CircuitError(f"shots is a positive integer, got {shots!r}")
    return int(shots)


def _draw_outcomes(rng: Any, p: np.ndarray, shots: int) -> np.ndarray:
    edges = np.cumsum(np.clip(p, 0, None))
    if not edges[-1] > 0:
        raise CircuitError("the circuit's probabilities are not finite: check its parameters for NaN")
    return np.minimum(np.searchsorted(edges, rng.random(shots) * edges[-1], side="right"), len(p) - 1)


class CircuitFunction:
    """A circuit with a measurement: call it with one tensor per parameter (by name, or in order).

    It is one differentiable operation, to any order, and works in ``ax.jit``, ``ax.vmap``, ``ax.export``
    (``.axm`` and ONNX) and the model server. Batch dimensions go in front of a parameter's shape and
    broadcast between parameters.
    """

    def __init__(self, circuit: Circuit, measure: str, squeeze: bool, shots: Optional[int], seed: Optional[int],
                 initial_state: bool) -> None:
        self.n_qubits = circuit.n_qubits
        self.program, columns = circuit._program()
        self.measure, self.squeeze = measure, squeeze
        self.shots = None if shots is None else _shots(shots)
        self._rng = None if shots is None or seed is None else np.random.default_rng(seed)
        self.params = dict(circuit.params)
        self.initial_state = initial_state
        self.names = list(self.params) + (["initial"] if initial_state else [])
        if initial_state and "initial" in self.params:
            raise CircuitError("a circuit with initial_state=True cannot have a parameter called 'initial'")
        self.outputs = measurement(measure, self.n_qubits, parse(self.program).noisy, "float32").outputs
        self._plan(columns)

    def _plan(self, columns: list) -> None:
        """Angles as gathers and one linear map: no Python loop over gates at run time."""
        offset, at = {}, 0
        for name, shape in self.params.items():
            offset[name] = at
            at += int(np.prod(shape, dtype=np.int64))
        keys = [[k for k in a.terms if k] for a in columns]
        products = sorted({k for row in keys for k in row if len(k) > 1}, key=lambda k: (len(k), k))
        degree = max([len(k) for k in products], default=1)
        flat = {k: offset[k[0][0]] + k[0][2] for row in keys for k in row if len(k) == 1}
        # products of entries become more features; shorter ones multiply by an added constant 1
        self._factors = [[offset[k[d][0]] + k[d][2] if d < len(k) else at for k in products] for d in range(degree)] \
            if products else None
        flat.update({k: at + i for i, k in enumerate(products)})
        self._const = np.array([a.terms.get((), 0.0) for a in columns])
        self._gather = self._matrix = None
        if all(len(row) == 1 for row in keys):
            self._gather = np.array([flat[row[0]] for row in keys], dtype=np.int64)
            self._scale = np.array([a.terms[row[0]] for a, row in zip(columns, keys)])
        else:
            self._matrix = np.zeros((at + len(products), len(columns)))
            for j, (a, row) in enumerate(zip(columns, keys)):
                for k in row:
                    self._matrix[flat[k], j] += a.terms[k]
        self._features = at + len(products)

    def _bind(self, args: tuple, kwargs: dict) -> dict:
        if len(args) > len(self.names):
            raise TypeError(f"the circuit takes {len(self.names)} parameters {self.names}, got {len(args)}")
        given = dict(zip(self.names, args))
        for k, v in kwargs.items():
            if k not in self.names or k in given:
                raise TypeError(f"parameter {k!r} " + ("given twice" if k in given else
                                                       f"is not one of the circuit's: {self.names}"))
            given[k] = v
        missing = [k for k in self.names if k not in given]
        if missing:
            raise TypeError(f"missing circuit parameters: {missing}")
        out = {}
        for k in self.names:
            t = as_tensor(given[k])
            if t.dtype.kind != "f":
                if t.dtype.kind not in "iub":
                    raise TypeError(f"parameter {k!r} must be real numbers, got {t.dtype}")
                t = t.astype(np.float64 if any(as_tensor(v).dtype == np.float64 for v in given.values())
                             else np.float32)
            shape = self.params.get(k, (1 << self.n_qubits,))
            if t.ndim < len(shape) or t.shape[t.ndim - len(shape):] != shape:
                raise CircuitError(f"parameter {k!r} has shape {shape} (batch dimensions go in front), got {t.shape}")
            out[k] = (t, t.shape[:t.ndim - len(shape)])
        return out

    def angles(self, *args: Any, **kwargs: Any) -> Tensor:
        """The gates' angles ``(..., P)`` for these parameters."""
        return self._angles(self._bind(args, kwargs))[0]

    def _angles(self, bound: dict) -> tuple:
        try:
            lead = np.broadcast_shapes(*[b for _, b in bound.values()])
        except ValueError:
            raise CircuitError("batch dimensions do not broadcast: "
                               + ", ".join(f"{k} {b}" for k, (_, b) in bound.items())) from None
        dtype = np.result_type(np.float16, *[t.dtype for t, _ in bound.values()]) if bound else np.dtype(np.float32)
        parts = []
        for name, shape in self.params.items():
            t, batch = bound[name]
            t = t.astype(dtype) if t.dtype != dtype else t
            if len(shape) != 1:
                t = t.reshape(batch + (int(np.prod(shape, dtype=np.int64)),))
            parts.append(t if batch == lead else _ops.broadcast_to(t, lead + t.shape[-1:]))
        if not parts:
            return _ops.zeros(lead + (len(self._const),), dtype=dtype), lead, dtype
        z = parts[0] if len(parts) == 1 else _ops.concatenate(parts, axis=-1)
        if self._factors is not None:
            ones = _ops.ones(lead + (1,), dtype=dtype)
            padded = _ops.concatenate([z, ones], axis=-1)
            product = padded[..., np.array(self._factors[0])]
            for index in self._factors[1:]:
                product = product * padded[..., np.array(index)]
            z = _ops.concatenate([z, product], axis=-1)
        if self._gather is not None:
            if not np.array_equal(self._gather, np.arange(self._features)):
                z = z[..., self._gather]
            if np.any(self._scale != 1):
                z = z * self._scale.astype(dtype)
        else:
            z = z @ self._matrix.astype(dtype)
        return (z + self._const.astype(dtype) if np.any(self._const) else z), lead, dtype

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        angles, lead, dtype = self._angles(self._bind(args, kwargs))
        inputs = [angles]
        if self.initial_state:
            t, batch = self._bind(args, kwargs)["initial"]
            t = t.astype(dtype)
            norm = (t * t).sum(axis=-1, keepdims=True).sqrt()
            if not STATE.observer and not np.all(norm.data > 0):
                raise CircuitError("an initial state must have a non-zero, finite norm")
            t = t / norm
            inputs.append(t if batch == lead else _ops.broadcast_to(t, lead + t.shape[-1:]))
        if self.shots is None:
            out = Measure.apply(*inputs, program=self.program, measure=self.measure)
        else:
            from ._shots import Sampled

            out = Sampled.apply(*inputs, program=self.program, measure=self.measure, shots=self.shots,
                                rng=self._rng)
        return out[..., 0] if self.squeeze else out

    def __repr__(self) -> str:
        return f"<{self.measure.split(' ')[0]} of a {self.n_qubits}-qubit circuit, parameters {self.names}>"
