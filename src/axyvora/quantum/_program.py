"""Circuits as text: the gate table, and the *program* that graphs and ``.axm`` files carry.

A :class:`~axyvora.quantum.Circuit` runs as one primitive op whose attributes must be JSON-serialisable
and hashable. A program is therefore a string, one instruction per ``;``::

    qubits 3; h 0; ry(a0) 1; rz(0.25) 2; cx 0 1; pauli[XYZ](a1) 0 1 2; depolarize(0.01) 1

* ``a0``, ``a1``, ... are the columns of the op's angle tensor. Each column is used by exactly one gate
  (expressions such as ``2 * w[0] + 1`` are evaluated before the op, with ordinary tensor ops), which is
  what makes the gradient of every gate available on its own.
* Numbers are fixed angles or parameters. Python's ``repr`` of a float reads back exactly.
* Qubit 0 is the most significant bit of a basis-state index: ``|q0 q1 ... >``, as in textbooks,
  PennyLane and Cirq (Qiskit numbers them the other way round).

Every rotation is ``exp(-i * coef * angle * G)``. The generator ``G`` is a tensor product with one factor per
wire: a Pauli matrix (``X``, ``Y``, ``Z``) or a projector (``1`` = \\|1><1\\|, ``0`` = \\|0><0\\|, for controls).
The simulators, the gradients and the ONNX lowering are all derived from these generators and from the
matrices of the fixed gates, so a gate is defined in one place only.
"""

from __future__ import annotations

import math
import re
import threading
from collections import OrderedDict
from typing import Any, Callable, NamedTuple, Optional

import numpy as np

__all__ = ["CircuitError", "SizedCache", "Fixed", "Rotation", "Instruction", "Program", "FIXED", "ROTATIONS",
           "CHANNELS", "MAX_QUBITS", "parse", "format_instruction", "channel_kraus", "rotation_spec", "shift_rule"]

#: a hard limit against typos and hostile files: 2**30 amplitudes already need 16 GiB
MAX_QUBITS = 30


class CircuitError(ValueError):
    """A circuit, observable or program is invalid."""


class SizedCache:
    """Compiled objects by key, the least recently used dropped once they hold more than ``limit`` bytes.

    Objects are shared between threads, so they must not change after ``make`` returns them.
    """

    def __init__(self, limit: int) -> None:
        self.limit, self.used = limit, 0
        self._items: "OrderedDict[Any, tuple]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any, make: Callable[[], Any], size: Callable[[Any], int]) -> Any:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key][0]
        value = make()  # not under the lock: another thread may make the same object, which costs only time
        with self._lock:
            if key not in self._items:
                self._items[key] = value, size(value)
                self.used += self._items[key][1]
                while self.used > self.limit and len(self._items) > 1:
                    self.used -= self._items.popitem(last=False)[1][1]
            return self._items[key][0]


class Fixed(NamedTuple):
    """A gate without parameters."""

    wires: int
    matrix: np.ndarray  #: complex128, ``(2**wires, 2**wires)``; the first wire is the most significant bit
    inverse: str  #: the name of the inverse gate


class Rotation(NamedTuple):
    """A one-parameter gate ``exp(-i * coef * angle * G)``."""

    factors: str  #: the generator: one of ``X Y Z 1 0`` per wire
    coef: float


_R2 = math.sqrt(0.5)
_I2 = np.eye(2)
_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1, -1]).astype(np.complex128)
_H = np.array([[_R2, _R2], [_R2, -_R2]], dtype=np.complex128)
_SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
_SWAP = np.eye(4, dtype=np.complex128)[[0, 2, 1, 3]]
_ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])


def _controlled(u: np.ndarray, controls: int = 1) -> np.ndarray:
    out = np.eye(len(u) << controls, dtype=np.complex128)
    out[-len(u):, -len(u):] = u
    return out


def _phase(angle: float) -> np.ndarray:
    return np.diag([1, complex(math.cos(angle), math.sin(angle))])


#: gates without parameters
FIXED = {
    "id": Fixed(1, _I2.astype(np.complex128), "id"),
    "x": Fixed(1, _X, "x"), "y": Fixed(1, _Y, "y"), "z": Fixed(1, _Z, "z"), "h": Fixed(1, _H, "h"),
    "s": Fixed(1, np.diag([1, 1j]), "sdg"), "sdg": Fixed(1, np.diag([1, -1j]), "s"),
    "t": Fixed(1, _phase(math.pi / 4), "tdg"), "tdg": Fixed(1, _phase(-math.pi / 4), "t"),
    "sx": Fixed(1, _SX, "sxdg"), "sxdg": Fixed(1, _SX.conj().T, "sx"),
    "cx": Fixed(2, _controlled(_X), "cx"), "cy": Fixed(2, _controlled(_Y), "cy"),
    "cz": Fixed(2, _controlled(_Z), "cz"), "ch": Fixed(2, _controlled(_H), "ch"),
    "swap": Fixed(2, _SWAP, "swap"),
    "iswap": Fixed(2, _ISWAP, "iswapdg"), "iswapdg": Fixed(2, _ISWAP.conj().T, "iswap"),
    "ccx": Fixed(3, _controlled(_X, 2), "ccx"), "ccz": Fixed(3, _controlled(_Z, 2), "ccz"),
    "cswap": Fixed(3, _controlled(_SWAP), "cswap"),
}

#: gates with one angle; ``pauli[WORD]`` is the general form
ROTATIONS = {
    "rx": Rotation("X", 0.5), "ry": Rotation("Y", 0.5), "rz": Rotation("Z", 0.5),
    "p": Rotation("1", -1.0),  # diag(1, exp(i * angle))
    "crx": Rotation("1X", 0.5), "cry": Rotation("1Y", 0.5), "crz": Rotation("1Z", 0.5),
    "cp": Rotation("11", -1.0),
    "rxx": Rotation("XX", 0.5), "ryy": Rotation("YY", 0.5), "rzz": Rotation("ZZ", 0.5),
}

#: noise channels on one qubit: name -> (number of parameters, what they are)
CHANNELS = {
    "depolarize": (1, "probability of an error: X, Y or Z, each with p / 3"),
    "bit_flip": (1, "probability of an X"),
    "phase_flip": (1, "probability of a Z"),
    "amplitude_damp": (1, "probability that |1> decays to |0>"),
    "phase_damp": (1, "probability of losing phase information"),
    "pauli_channel": (3, "probabilities of X, Y and Z"),
}


class Instruction(NamedTuple):
    """One step of a program."""

    name: str
    wires: tuple
    #: column of the angle tensor, or None when the angle is ``value`` or the gate has none
    slot: Optional[int] = None
    #: fixed angle of a rotation
    value: Optional[float] = None
    #: generator factors of ``pauli[...]``
    word: str = ""
    #: channel parameters, or the entries of a ``unitary`` (real and imaginary parts, row by row)
    data: tuple = ()


class Program(NamedTuple):
    """A parsed program. Equal strings give the same object (:func:`parse` is cached)."""

    text: str
    n_qubits: int
    instructions: tuple
    n_angles: int
    noisy: bool  #: contains channels, so it needs density matrices


def rotation_spec(ins: Instruction) -> Rotation:
    """Generator and coefficient of a rotation instruction."""
    return Rotation(ins.word, 0.5) if ins.name == "pauli" else ROTATIONS[ins.name]


def shift_rule(spec: Rotation) -> tuple:
    """``((coefficient, shift), ...)`` with ``df/da = sum(c * f(a + s))`` for any expectation value ``f``.

    ``f`` is a trigonometric polynomial in the angle whose frequencies are the differences of the
    generator's eigenvalues: only 1 for Pauli words and phases (two terms), 1/2 and 1 once a control
    adds the eigenvalue 0 (four terms). The rule is exact, not a finite difference.
    """
    if any(f in "XYZ" for f in spec.factors) and any(f in "01" for f in spec.factors):
        a, b = (math.sqrt(2) + 1) / (4 * math.sqrt(2)), (math.sqrt(2) - 1) / (4 * math.sqrt(2))
        return ((a, math.pi / 2), (-a, -math.pi / 2), (-b, 3 * math.pi / 2), (b, -3 * math.pi / 2))
    return ((0.5, math.pi / 2), (-0.5, -math.pi / 2))


def channel_kraus(name: str, params: tuple) -> list:
    """The Kraus operators ``[K]`` of a channel: ``rho -> sum(K rho K^dagger)``."""
    p = params[0]
    if name == "depolarize":
        px = py = pz = p / 3
    elif name == "bit_flip":
        px, py, pz = p, 0.0, 0.0
    elif name == "phase_flip":
        px, py, pz = 0.0, 0.0, p
    elif name == "pauli_channel":
        px, py, pz = params
    elif name == "amplitude_damp":
        return [np.array([[1, 0], [0, math.sqrt(1 - p)]]), np.array([[0, math.sqrt(p)], [0, 0]])]
    elif name == "phase_damp":
        return [np.array([[1, 0], [0, math.sqrt(1 - p)]]), np.array([[0, 0], [0, math.sqrt(p)]])]
    else:
        raise CircuitError(f"unknown channel {name!r}")
    rest = max(0.0, 1.0 - px - py - pz)
    return [math.sqrt(q) * m for q, m in ((rest, _I2), (px, _X), (py, _Y), (pz, _Z)) if q > 0]


def format_instruction(ins: Instruction) -> str:
    """The text of one instruction (what :func:`parse` reads)."""
    args = f"a{ins.slot}" if ins.slot is not None else repr(float(ins.value)) if ins.value is not None else \
        ",".join(repr(float(v)) for v in ins.data)
    word = f"[{ins.word}]" if ins.word else ""
    return f"{ins.name}{word}{f'({args})' if args else ''} {' '.join(map(str, ins.wires))}"


_INSTRUCTION = re.compile(r"([a-z][a-z0-9_]*)(?:\[([XYZ01]+)\])?(?:\(([^()]*)\))?((?:\s+\d+)+)")


_PROGRAMS = SizedCache(1 << 25)


def parse(text: str) -> Program:
    """Parse and check a program (cached); the errors name the instruction."""
    return _PROGRAMS.get(text, lambda: _parse(text), lambda p: 8 * len(text))  # about what its objects take


def _parse(text: str) -> Program:
    parts = [p.strip() for p in text.split(";") if p.strip()]
    head = re.fullmatch(r"qubits\s+(\d+)", parts[0]) if parts else None
    if head is None:
        raise CircuitError("a program starts with `qubits N`")
    n = int(head.group(1))
    if not 1 <= n <= MAX_QUBITS:
        raise CircuitError(f"a circuit has 1 to {MAX_QUBITS} qubits, got {n}")
    out, slots, noisy = [], [], False
    for part in parts[1:]:
        m = _INSTRUCTION.fullmatch(part)
        if m is None:
            raise CircuitError(f"cannot read the instruction {part!r}")
        name, word, args, wires = m.group(1), m.group(2) or "", m.group(3), tuple(map(int, m.group(4).split()))
        if len(set(wires)) != len(wires):
            raise CircuitError(f"{part!r}: a gate acts on distinct qubits")
        if max(wires) >= n:
            raise CircuitError(f"{part!r}: qubit {max(wires)} does not exist (the circuit has {n})")
        slot = value = None
        data: tuple = ()
        if name in ROTATIONS or name == "pauli":
            want = len(word) if name == "pauli" else len(ROTATIONS[name].factors)
            if args is not None and re.fullmatch(r"a\d+", args.strip()):
                slot = int(args.strip()[1:])
                slots.append(slot)
            else:
                value = _floats(args, 1, part)[0]
        elif name in FIXED:
            want = FIXED[name].wires
            if args is not None:
                raise CircuitError(f"{part!r}: {name} takes no parameter")
        elif name in CHANNELS:
            want, noisy = 1, True
            data = _floats(args, CHANNELS[name][0], part)
            if min(data) < 0 or sum(data) > 1 + 1e-12:
                raise CircuitError(f"{part!r}: channel parameters are probabilities")
        elif name == "unitary":
            want = len(wires)
            data = _floats(args, 2 * 4 ** want, part)
            u = _unitary(data)
            if not np.allclose(u @ u.conj().T, np.eye(len(u)), atol=1e-6):
                raise CircuitError(f"unitary on {wires}: the matrix is not unitary")
        else:
            raise CircuitError(f"unknown gate {name!r}")
        if word and name != "pauli":
            raise CircuitError(f"{part!r}: only pauli takes a word in brackets")
        if len(wires) != want or want == 0:
            raise CircuitError(f"{part!r}: {name} acts on {want} qubit{'s' if want != 1 else ''}, got {len(wires)}")
        out.append(Instruction(name, wires, slot, value, word, data))
    if sorted(slots) != list(range(len(slots))):
        raise CircuitError("the angle columns a0, a1, ... must each be used by exactly one gate")
    return Program(text, n, tuple(out), len(slots), noisy)


def _floats(args: Optional[str], count: int, part: str) -> tuple:
    try:
        values = tuple(float(v) for v in (args or "").split(",") if v.strip())
    except ValueError:
        raise CircuitError(f"{part!r}: parameters are numbers or an angle column such as a0") from None
    if len(values) != count or not all(math.isfinite(v) for v in values):
        raise CircuitError(f"{part!r}: needs {count} finite parameter{'s' if count != 1 else ''}")
    return values


def _unitary(data: tuple) -> np.ndarray:
    flat = np.asarray(data, dtype=np.float64)
    size = math.isqrt(len(flat) // 2)
    return (flat[0::2] + 1j * flat[1::2]).reshape(size, size)


def fixed_matrix(ins: Instruction) -> np.ndarray:
    """The matrix of a gate without a trainable angle (fixed gates, ``unitary``, rotations by a number)."""
    if ins.name in FIXED:
        return FIXED[ins.name].matrix
    if ins.name == "unitary":
        return _unitary(ins.data)
    spec = rotation_spec(ins)
    g = np.ones((1, 1), dtype=np.complex128)
    for f in spec.factors:
        g = np.kron(g, {"X": _X, "Y": _Y, "Z": _Z, "1": np.diag([0, 1]), "0": np.diag([1, 0])}[f])
    # G**3 == G for every generator here (eigenvalues 0 and +-1), so the exponential has a closed form
    angle = spec.coef * ins.value
    return np.eye(len(g)) + (math.cos(angle) - 1) * (g @ g) - 1j * math.sin(angle) * g
