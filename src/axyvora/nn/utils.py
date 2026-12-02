"""Training utilities: gradient clipping, parameter <-> vector conversion."""

from __future__ import annotations

import math
from typing import Iterable, Union

import numpy as np

from .._state import no_grad
from .._tensor import Tensor, _make

__all__ = ["clip_grad_norm_", "clip_grad_value_", "parameters_to_vector", "vector_to_parameters",
           "grad_norm"]

Params = Union[Tensor, Iterable[Tensor]]


def _params(parameters: Params) -> list[Tensor]:
    if isinstance(parameters, Tensor):
        return [parameters]
    return [p for p in parameters if p.grad is not None]


def grad_norm(parameters: Params, norm_type: float = 2.0) -> float:
    """Global norm of all gradients (without modifying them)."""
    ps = _params(parameters)
    if not ps:
        return 0.0
    if norm_type == math.inf:
        return float(max(np.abs(p.grad.data).max() for p in ps))
    total = sum(float((np.abs(p.grad.data.astype(np.float64)) ** norm_type).sum()) for p in ps)
    return total ** (1.0 / norm_type)


def clip_grad_norm_(parameters: Params, max_norm: float, norm_type: float = 2.0,
                    error_if_nonfinite: bool = False) -> Tensor:
    """Rescale gradients so their global norm is at most ``max_norm``. Returns the original norm."""
    ps = _params(parameters)
    total = grad_norm(ps, norm_type)
    if error_if_nonfinite and not math.isfinite(total):
        raise RuntimeError(f"the total norm of order {norm_type} for gradients is non-finite")
    coef = max_norm / (total + 1e-6)
    if coef < 1.0:
        with no_grad():
            for p in ps:
                p.grad.data = p.grad.data * coef
    return _make(np.asarray(total, dtype=np.float32))


def clip_grad_value_(parameters: Params, clip_value: float) -> None:
    for p in _params(parameters):
        p.grad.data = np.clip(p.grad.data, -clip_value, clip_value)


def parameters_to_vector(parameters: Iterable[Tensor]) -> Tensor:
    return _make(np.concatenate([p.data.reshape(-1) for p in parameters]))


def vector_to_parameters(vec: Tensor, parameters: Iterable[Tensor]) -> None:
    arr = vec.data
    pos = 0
    with no_grad():
        for p in parameters:
            n = p.numel()
            p.copy_(arr[pos:pos + n].reshape(p.shape))
            pos += n
