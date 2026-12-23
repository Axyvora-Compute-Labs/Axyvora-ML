"""Quantum circuits as ``nn`` modules, to mix with classical layers in one model."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from .._tensor import Parameter, Tensor
from ..nn import init
from ..nn.modules.module import Module
from ._program import CircuitError
from .circuit import Circuit, CircuitFunction, Param
from .library import angle_encoding, entangle, strongly_entangling
from .observables import Z

__all__ = ["QuantumLayer", "VariationalLayer"]


class QuantumLayer(Module):
    """A :class:`~axyvora.quantum.CircuitFunction` as a layer.

    ``input`` names the circuit parameter that receives the layer's input; every other parameter becomes a
    trainable weight of the same name, initialised uniformly in ``[-pi, pi]`` unless ``weights`` gives values::

        layer = QuantumLayer(qc.expval([Z(0), Z(1)]), input="x")
        model = ax.Sequential(ax.Linear(8, 2), layer, ax.Linear(2, 3))
    """

    def __init__(self, function: CircuitFunction, input: Optional[str] = "x",  # noqa: A002
                 weights: Optional[dict] = None) -> None:
        super().__init__()
        if input is not None and input not in function.names:
            raise CircuitError(f"the circuit has no parameter {input!r}; it has {function.names}")
        weights = dict(weights or {})
        unknown = set(weights) - (set(function.params) - {input})
        if unknown:
            raise CircuitError(f"weights for unknown parameters: {sorted(unknown)}")
        self.function, self.input = function, input
        self._weight_names = [k for k in function.names if k != input]
        for name in self._weight_names:
            if name == "initial":
                raise CircuitError("an initial state can only be the layer's input: use input='initial'")
            if hasattr(self, name):
                raise CircuitError(f"rename the circuit parameter {name!r}: modules already use that name")
            shape = function.params[name]
            if name in weights:
                value = np.array(weights[name], dtype=np.float32)
                if value.shape != shape:
                    raise CircuitError(f"weights[{name!r}] has shape {value.shape}, the circuit needs {shape}")
                setattr(self, name, Parameter(value))
            else:
                setattr(self, name, init.uniform_(Parameter(np.empty(shape, np.float32)), -math.pi, math.pi))

    def forward(self, x: Any = None) -> Tensor:
        values = {k: getattr(self, k) for k in self._weight_names}
        if self.input is not None:
            values[self.input] = x
        return self.function(**values)

    def extra_repr(self) -> str:
        return f"qubits={self.function.n_qubits}, input={self.input!r}, outputs={self.function.outputs}"


class VariationalLayer(QuantumLayer):
    """``n_qubits`` features in, one ``<Z>`` per qubit out, through a trainable circuit.

    The features are rotation angles, so scale them to a few radians (a ``Tanh`` in front works well).
    ``reupload=True`` encodes them again before every layer, which lets the circuit represent higher
    frequencies of its input. ``ansatz`` is ``"strong"`` (three angles per qubit and layer) or ``"basic"``
    (one ``ry``).
    """

    def __init__(self, n_qubits: int, layers: int = 2, encoding: str = "y", ansatz: str = "strong",
                 reupload: bool = False, shots: Optional[int] = None) -> None:
        if layers < 1:
            raise CircuitError(f"layers must be positive, got {layers}")
        if ansatz not in ("strong", "basic"):
            raise CircuitError(f"ansatz is 'strong' or 'basic', got {ansatz!r}")
        x = Param("x", n_qubits)
        w = Param("weight", (layers, n_qubits, 3) if ansatz == "strong" else (layers, n_qubits))
        qc = Circuit(n_qubits)
        for layer in range(layers):
            if layer == 0 or reupload:
                angle_encoding(qc, x, encoding)
            if ansatz == "strong":
                strongly_entangling(qc, w[layer:layer + 1])
            else:
                qc.ry(w[layer], range(n_qubits))
                entangle(qc)
        super().__init__(qc.expval([Z(q) for q in range(n_qubits)], shots=shots), input="x")
        self.circuit = qc
