"""Quantum machine learning: differentiable circuits, simulated exactly on the CPU.

::

    import axyvora as ax
    from axyvora.quantum import Circuit, Param, X, Z

    x, w = Param("x", 2), Param("w", (3, 2))
    qc = Circuit(2).ry(x, [0, 1])
    for row in w:
        qc.rx(row, [0, 1]).cx(0, 1)
    f = qc.expval([Z(0), X(0) @ X(1)])       # a differentiable function
    y = f(x=features, w=weights)             # (batch, 2)

    model = ax.Sequential(ax.Linear(8, 4), ax.Tanh(), ax.quantum.VariationalLayer(4), ax.Linear(4, 3))
    model.save("hybrid.axm")                 # trains, exports and serves like any other model

A circuit is one primitive operation. Its gradient uses the adjoint method (all angles in one reverse
sweep), higher derivatives use exact parameter-shift rules, and ``ax.jit``, ``ax.vmap``, ``.axm``, ONNX and
the model server handle it like the other operations.

* **Circuits**: :class:`Circuit`, :class:`Param`, observables (:func:`X`, :func:`Y`, :func:`Z`), drawing,
  sampling, finite shots, OpenQASM export and import (:mod:`.qasm`).
* **Layers**: :class:`QuantumLayer`, :class:`VariationalLayer`.
* **Algorithms**: :func:`vqe`, :func:`qaoa`, :class:`QuantumKernelClassifier`, the quantum natural gradient.
* **Analysis**: entanglement, fidelity, :func:`classical_shadow`, :func:`gradient_variance` (barren plateaus).
* **Noise**: :class:`NoiseModel`, :func:`zero_noise_extrapolation`.

This is a simulator: memory doubles with every qubit, and it gives no quantum speed-up. To run on quantum
hardware, export OpenQASM. ``docs/quantum.md`` is the guide.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _onnx, library, qasm  # noqa: F401  (_onnx registers the ONNX lowering)
from ._program import CircuitError
from .analysis import (
    ClassicalShadow,
    classical_shadow,
    entanglement_entropy,
    fidelity,
    purity,
    reduced_density_matrix,
)
from .circuit import Angle, Circuit, CircuitFunction, Param
from .library import angle_encoding, strongly_entangling, zz_feature_map
from .noise import NoiseModel, fold, zero_noise_extrapolation
from .observables import I, Observable, X, Y, Z, pauli

if TYPE_CHECKING:
    from .algorithms import (
        QuantumKernelClassifier,
        gradient_variance,
        kernel_matrix,
        metric_tensor,
        minimize,
        qaoa,
        vqe,
    )
    from .layers import QuantumLayer, VariationalLayer

__all__ = ["Circuit", "CircuitFunction", "Param", "Angle", "CircuitError", "Observable", "X", "Y", "Z", "I", "pauli",
           "angle_encoding", "strongly_entangling", "zz_feature_map", "NoiseModel", "fold",
           "zero_noise_extrapolation", "QuantumLayer", "VariationalLayer", "vqe", "qaoa", "minimize",
           "metric_tensor", "kernel_matrix", "QuantumKernelClassifier", "gradient_variance", "reduced_density_matrix",
           "entanglement_entropy", "purity", "fidelity", "classical_shadow", "ClassicalShadow", "library", "qasm"]

#: names that need the training library, which the inference-only package leaves out
_LAZY = {"QuantumLayer": "layers", "VariationalLayer": "layers", "vqe": "algorithms", "qaoa": "algorithms",
         "minimize": "algorithms", "metric_tensor": "algorithms", "kernel_matrix": "algorithms",
         "QuantumKernelClassifier": "algorithms", "gradient_variance": "algorithms"}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module("." + _LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(set(globals()) | set(_LAZY))
