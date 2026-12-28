"""Variational algorithms, quantum kernels and the quantum natural gradient."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional, Sequence

import numpy as np

from .._state import RNG
from .._tensor import Parameter, Tensor, as_tensor
from ..ml.base import BaseEstimator, ClassifierMixin, NotFittedError
from ._program import CircuitError
from .circuit import Circuit, CircuitFunction, Param
from .library import maxcut
from .observables import Observable

__all__ = ["minimize", "vqe", "VQEResult", "qaoa", "QAOAResult", "metric_tensor", "gradient_variance",
           "kernel_matrix", "QuantumKernelClassifier"]


class VQEResult(NamedTuple):
    energy: float  #: the lowest energy found
    params: dict  #: the parameters that give it
    history: list  #: the energy before each step, and at the end


def _start(function: CircuitFunction, params: Optional[dict], seed: Optional[int], scale: float) -> dict:
    rng = RNG.generator if seed is None else np.random.default_rng(seed)
    params = dict(params or {})
    unknown = set(params) - set(function.params)
    if unknown:
        raise CircuitError(f"unknown circuit parameters: {sorted(unknown)}")
    return {k: Parameter(np.array(params[k], dtype=np.float64) if k in params
                         else rng.uniform(-scale, scale, size=shape)) for k, shape in function.params.items()}


def minimize(function: CircuitFunction, params: Optional[dict] = None, steps: int = 200, lr: float = 0.1,
             optimizer: Any = None, tol: float = 1e-9, seed: Optional[int] = None,
             init_scale: float = 0.1) -> VQEResult:
    """Minimise a circuit's (single) expectation value over all its parameters, in float64.

    ``optimizer`` is a function from parameters to an ``ax.optim`` optimizer (default: Adam with ``lr``), or
    ``"qng"`` for the quantum natural gradient. Stops early when the energy changes by less than ``tol``
    over ten steps. Parameters without a starting value are drawn from ``[-init_scale, init_scale]``.
    """
    from .. import optim

    if function.outputs != 1:
        raise CircuitError("minimize needs a function with one output")
    if not function.params:
        raise CircuitError("the circuit has no parameters to optimise")
    weights = _start(function, params, seed, init_scale)
    natural = optimizer == "qng"
    opt = None if natural else (optimizer or (lambda ps: optim.Adam(ps, lr=lr)))(list(weights.values()))
    history: list = []
    best: Any = (np.inf, {})
    for step in range(steps + 1):
        energy = function(**weights).sum()
        value = energy.item()
        if not np.isfinite(value):
            raise FloatingPointError(f"the energy became {value} at step {step}: lower the learning rate")
        history.append(value)
        if value < best[0]:
            best = (value, {k: v.numpy().copy() for k, v in weights.items()})
        if step == steps or (len(history) > 10 and max(history[-11:]) - min(history[-11:]) < tol):
            break
        for v in weights.values():
            v.grad = None
        energy.backward()
        if not natural:
            opt.step()
            continue
        g = np.concatenate([v.grad.numpy().reshape(-1) for v in weights.values()])
        metric = metric_tensor(function, **weights)
        move, at = np.linalg.solve(metric + 1e-3 * np.eye(len(g)), g), 0
        for v in weights.values():
            v.data = v.data - lr * move[at:at + v.data.size].reshape(v.shape)
            at += v.data.size
    return VQEResult(best[0], best[1], history)


def vqe(hamiltonian: Observable, ansatz: Circuit, **options: Any) -> VQEResult:
    """Variational quantum eigensolver: the lowest energy the ``ansatz`` reaches, an upper bound of the
    ground-state energy (:meth:`.Observable.ground_state` gives the exact one for small systems).
    Options are those of :func:`minimize`."""
    return minimize(ansatz.expval(hamiltonian), **options)


class QAOAResult(NamedTuple):
    cut: float  #: size of the best cut sampled
    partition: str  #: that cut, one bit per node
    expected_cut: float  #: average cut size of the final state
    params: dict
    history: list


def qaoa(edges: Sequence[tuple], n_nodes: Optional[int] = None, layers: int = 2, shots: int = 1024,
         seed: Optional[int] = None, **options: Any) -> QAOAResult:
    """MaxCut with the quantum approximate optimisation algorithm. ``edges`` are ``(a, b)`` or ``(a, b, weight)``."""
    edges = [tuple(e) for e in edges]
    if not edges or any(e[0] == e[1] for e in edges):
        raise CircuitError("qaoa needs at least one edge, and no edge from a node to itself")
    n = max(max(e[0], e[1]) for e in edges) + 1 if n_nodes is None else n_nodes
    gamma, beta = Param("gamma", layers), Param("beta", layers)
    qc = Circuit(n).h(range(n))
    for layer in range(layers):
        for e in edges:
            qc.rzz(-(e[2] if len(e) > 2 else 1.0) * gamma[layer], e[0], e[1])
        qc.rx(2 * beta[layer], range(n))
    cost = maxcut(edges)
    ramp = (np.arange(layers) + 0.5) / layers  # an annealing schedule: a much better start than random angles
    options.setdefault("params", {"gamma": 0.7 * ramp, "beta": 0.7 * (1 - ramp)})
    result = minimize(qc.expval(-cost), seed=seed, **options)
    bits = np.unique(qc.sample(shots, seed, **result.params), axis=0)
    sizes = np.zeros(len(bits))
    for e in edges:
        sizes += (e[2] if len(e) > 2 else 1.0) * (bits[:, e[0]] != bits[:, e[1]])
    best = int(np.argmax(sizes))
    return QAOAResult(float(sizes[best]), "".join(map(str, bits[best])), -result.energy, result.params, result.history)


def metric_tensor(function: CircuitFunction, **params: Any) -> np.ndarray:
    """The Fubini-Study metric of a noiseless circuit's state with respect to all its parameters.

    ``g_ij = Re(<d_i psi | d_j psi> - <d_i psi | psi><psi | d_j psi>)``, a quarter of the quantum Fisher
    information, with the parameters flattened in the function's order.
    """
    from ..func import jacrev
    from ._program import parse, rotation_spec
    from ._simulator import final_state

    program = parse(function.program)
    if program.noisy:
        raise CircuitError("the metric tensor is defined for circuits without noise")
    values = {k: as_tensor(params[k]).numpy().astype(np.float64) for k in function.params}
    angles = function.angles(**values).numpy()
    if angles.ndim != 1:
        raise CircuitError("metric_tensor takes one set of parameters, not a batch")
    psi = final_state(function.program, angles[None])[0]
    # exp(-i c a G) = 1 + (cos(c a) - 1) G^2 - i sin(c a) G: a central difference with a shift of pi / (2 c)
    # gives the derivative exactly
    d = np.empty((len(angles), len(psi)), dtype=np.complex128)
    for ins in program.instructions:
        if ins.slot is not None:
            c = rotation_spec(ins).coef
            plus, minus = angles.copy(), angles.copy()
            plus[ins.slot] += np.pi / (2 * c)
            minus[ins.slot] -= np.pi / (2 * c)
            d[ins.slot] = c / 2 * (final_state(function.program, plus[None])[0]
                                   - final_state(function.program, minus[None])[0])
    overlap = d.conj() @ psi
    metric = (d.conj() @ d.T - np.outer(overlap, overlap.conj())).real
    names = list(function.params)
    jac = jacrev(lambda *a: function.angles(*a), argnums=tuple(range(len(names))))(
        *[Tensor(values[k]) for k in names])
    j = np.concatenate([b.numpy().reshape(len(angles), -1) for b in jac], axis=1)
    return j.T @ metric @ j


def gradient_variance(function: CircuitFunction, samples: int = 200, seed: Optional[int] = None,
                      **fixed: Any) -> dict:
    """The variance of every angle's gradient over random parameters: a test for barren plateaus.

    Where it falls exponentially with the number of qubits, training from a random start does not work: use fewer
    layers, observables on few qubits, or a start near zero. Parameters are drawn from ``[-pi, pi)``, except those given
    in ``fixed`` (the data, for example). Returns ``{parameter: variances}``.
    """
    if function.outputs != 1:
        raise CircuitError("gradient_variance needs a function with one output")
    unknown, free = set(fixed) - set(function.params), [k for k in function.params if k not in fixed]
    if unknown or not free or samples < 2:
        raise CircuitError(f"unknown circuit parameters: {sorted(unknown)}" if unknown else
                           "gradient_variance needs a parameter to vary and samples >= 2")
    rng = RNG.generator if seed is None else np.random.default_rng(seed)
    grads: dict = {k: [] for k in free}
    for at in range(0, samples, 32):  # in batches: every sample is a circuit of its own
        batch = (min(32, samples - at),)
        weights = {k: Parameter(rng.uniform(-np.pi, np.pi, size=batch + tuple(function.params[k]))) for k in free}
        function(**weights, **fixed).sum().backward()
        for k, w in weights.items():
            grads[k].append(w.grad.numpy())
    return {k: np.concatenate(g).var(axis=0) for k, g in grads.items()}


def kernel_matrix(feature_map: Circuit, a: Any, b: Any = None) -> np.ndarray:
    """The fidelity kernel ``|<phi(a_i) | phi(b_j)>|**2`` of a circuit with one parameter, the data point."""
    if len(feature_map.params) != 1 or feature_map.is_noisy:
        raise CircuitError("a feature map is a noiseless circuit with one parameter, the data")
    name = next(iter(feature_map.params))

    def states(x: Any) -> np.ndarray:
        x = np.asarray(x.numpy() if isinstance(x, Tensor) else x, dtype=np.float64)
        if x.ndim != 2:
            raise CircuitError(f"kernel_matrix takes (samples, features), got shape {x.shape}")
        return feature_map.state(**{name: x})

    left = states(a)
    right = left if b is None else states(b)
    return np.abs(left.conj() @ right.T) ** 2


class QuantumKernelClassifier(BaseEstimator, ClassifierMixin):
    """Classification by kernel ridge regression on a quantum kernel, one output per class.

    ``feature_map`` is a circuit with one parameter (``zz_feature_map`` for example) or a function
    ``n_features -> Circuit``. ``alpha`` is the ridge penalty. ``kernel`` may instead be any function
    ``(a, b) -> matrix``, to compare with a classical kernel under the same classifier.
    """

    def __init__(self, feature_map: Any = None, alpha: float = 1e-2, kernel: Optional[Callable] = None) -> None:
        self.feature_map, self.alpha, self.kernel = feature_map, alpha, kernel

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.kernel(a, b) if self.kernel is not None else kernel_matrix(self._map, a, b)

    def fit(self, x: Any, y: Any) -> "QuantumKernelClassifier":
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
        if x.ndim != 2 or len(x) != len(y) or not len(x):
            raise ValueError(f"fit takes (samples, features) and one label per sample, got {x.shape} and {y.shape}")
        if self.kernel is None:
            fm = self.feature_map
            if fm is None:
                from .library import zz_feature_map

                fm = zz_feature_map(Circuit(x.shape[1]), Param("x", x.shape[1]))
            self._map = fm if isinstance(fm, Circuit) else fm(x.shape[1])
        self.classes_, index = np.unique(y, return_inverse=True)
        targets = np.where(index.reshape(-1, 1) == np.arange(len(self.classes_)), 1.0, -1.0)
        k = self._kernel(x, x)
        self._x, self._mean = x, targets.mean(axis=0)
        self._dual = np.linalg.solve(k + self.alpha * np.eye(len(x)), targets - self._mean)
        return self

    def decision_function(self, x: Any) -> np.ndarray:
        """``(samples, classes)`` scores."""
        if not hasattr(self, "_dual"):
            raise NotFittedError("call fit first")
        return self._kernel(np.asarray(x, dtype=np.float64), self._x) @ self._dual + self._mean

    def predict(self, x: Any) -> np.ndarray:
        scores = self.decision_function(x)
        return self.classes_[np.argmax(scores, axis=1)]
