"""Hardware noise: turn an ideal circuit into a noisy one, and reduce the error it causes.

::

    device = NoiseModel(one_qubit=0.001, two_qubit=0.01, readout=0.02)
    noisy = device.apply(qc)                 # a circuit with channels: simulated with density matrices
    noisy.expval(Z(0))(x, w)                 # exact expectation under that noise, differentiable
    zero_noise_extrapolation(qc, Z(0), device)(x, w)      # estimates the noiseless value from noisier runs
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from .._tensor import Tensor
from ._program import CHANNELS, CircuitError
from .circuit import Circuit

__all__ = ["NoiseModel", "fold", "zero_noise_extrapolation"]


class NoiseModel:
    """Errors after every gate and before measurement.

    ``one_qubit`` and ``two_qubit`` are depolarizing probabilities applied to each qubit of a gate (gates on
    three or more qubits count as two-qubit gates); ``amplitude_damping`` and ``phase_damping`` are applied to
    each qubit of every gate; ``readout`` is the probability that a measured bit is flipped.
    """

    def __init__(self, one_qubit: float = 0.0, two_qubit: float = 0.0, amplitude_damping: float = 0.0,
                 phase_damping: float = 0.0, readout: float = 0.0) -> None:
        self.one_qubit, self.two_qubit = float(one_qubit), float(two_qubit)
        self.amplitude_damping, self.phase_damping = float(amplitude_damping), float(phase_damping)
        self.readout = float(readout)
        for name, value in vars(self).items():
            if not 0 <= value <= (0.5 if name == "readout" else 1):
                raise CircuitError(f"{name} is a probability{' up to 0.5' if name == 'readout' else ''}, got {value}")

    def apply(self, circuit: Circuit) -> Circuit:
        """A copy of ``circuit`` with this noise."""
        out = Circuit(circuit.n_qubits)
        for op in circuit._ops:
            out._add(op.name, op.wires, op.angle, op.word, op.data)
            if op.name in CHANNELS:
                continue
            error = self.one_qubit if len(op.wires) == 1 else self.two_qubit
            for name, p in (("depolarize", error), ("amplitude_damp", self.amplitude_damping),
                            ("phase_damp", self.phase_damping)):
                if p:
                    out.channel(name, p, op.wires)
        if self.readout:  # shrinks every Pauli expectation by 1 - 2 * readout, as flipping the measured bit does
            out.channel("depolarize", 1.5 * self.readout, range(circuit.n_qubits))
        return out

    def __repr__(self) -> str:
        return "NoiseModel(" + ", ".join(f"{k}={v}" for k, v in vars(self).items() if v) + ")"


def fold(circuit: Circuit, scale: int) -> Circuit:
    """The same computation with ``scale`` (odd) times as many gates: ``C (C^-1 C) (C^-1 C) ...``."""
    if scale < 1 or scale % 2 == 0:
        raise CircuitError(f"the folding scale is an odd positive integer, got {scale}")
    out = circuit.copy()
    for _ in range(scale // 2):
        out.compose(circuit.inverse()).compose(circuit)
    return out


def zero_noise_extrapolation(circuit: Circuit, observables: Any, model: NoiseModel,
                             scales: Sequence[int] = (1, 3, 5), degree: int = 2) -> Callable[..., Tensor]:
    """Expectation values extrapolated to zero gate noise: a differentiable function of the parameters.

    Runs the circuit with its gates repeated ``scales`` times, fits a polynomial of ``degree`` in the scale and
    evaluates it at 0. This reduces gate errors but not readout errors, which do not grow with the circuit,
    and it amplifies statistical noise. ``degree = len(scales) - 1`` is Richardson extrapolation.
    """
    scales = [int(s) for s in scales]
    if not 0 < degree < len(set(scales)):
        raise CircuitError(f"degree {degree} needs more than {degree} different scales, got {scales}")
    weights = np.linalg.pinv(np.vander(np.array(scales, dtype=np.float64), degree + 1, increasing=True))[0]
    functions = [model.apply(fold(circuit, s)).expval(observables) for s in scales]

    def extrapolated(*args: Any, **params: Any) -> Tensor:
        parts = [f(*args, **params) * float(w) for f, w in zip(functions, weights)]
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out

    return extrapolated
