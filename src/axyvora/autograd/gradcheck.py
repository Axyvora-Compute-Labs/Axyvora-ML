"""Numerical gradient checking (finite differences vs. autograd)."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from .._state import enable_grad, no_grad
from .._tensor import Tensor, _make
from .engine import grad as _grad


def _outputs(out: Any) -> list[Tensor]:
    if isinstance(out, Tensor):
        return [out]
    return [o for o in out if isinstance(o, Tensor)]


def _projected(fn: Callable, inputs: Sequence[Tensor], cotangents: list[np.ndarray]) -> Tensor:
    outs = _outputs(fn(*inputs))
    total = None
    for o, v in zip(outs, cotangents):
        term = (o * _make(v.astype(o.dtype))).sum()
        total = term if total is None else total + term
    return total


def gradcheck(
    fn: Callable[..., Any],
    inputs: Sequence[Tensor],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    raise_exception: bool = True,
    seed: int = 0,
) -> bool:
    """Compare autograd gradients of ``fn`` with central finite differences.

    ``fn`` is reduced to a scalar with a random projection of its outputs.
    Use ``float64`` inputs for meaningful precision.
    """
    rng = np.random.default_rng(seed)
    inputs = list(inputs)
    with no_grad():
        outs = _outputs(fn(*inputs))
    cot = [rng.standard_normal(o.shape) for o in outs]
    diff_inputs = [t for t in inputs if isinstance(t, Tensor) and t.requires_grad]
    loss = _projected(fn, inputs, cot)
    analytic = _grad(loss, diff_inputs, allow_unused=True)
    for t, a in zip(diff_inputs, analytic):
        a_arr = np.zeros(t.shape) if a is None else np.asarray(a.data, dtype=np.float64)
        num = np.zeros(t.shape, dtype=np.float64)
        flat = t.data.reshape(-1)
        nflat = num.reshape(-1)
        for i in range(flat.size):
            orig = flat[i].copy()
            flat[i] = orig + eps
            with no_grad():
                fp = float(_projected(fn, inputs, cot).item())
            flat[i] = orig - eps
            with no_grad():
                fm = float(_projected(fn, inputs, cot).item())
            flat[i] = orig
            nflat[i] = (fp - fm) / (2 * eps)
        if not np.allclose(a_arr, num, atol=atol, rtol=rtol):
            if raise_exception:
                err = np.max(np.abs(a_arr - num))
                raise AssertionError(
                    f"gradient mismatch for input of shape {t.shape}: max abs error {err:.3e}\n"
                    f"analytic:\n{a_arr}\nnumerical:\n{num}"
                )
            return False
    return True


def gradgradcheck(
    fn: Callable[..., Any],
    inputs: Sequence[Tensor],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    raise_exception: bool = True,
    seed: int = 1,
) -> bool:
    """Check second derivatives by gradchecking the (projected) first gradients."""
    rng = np.random.default_rng(seed)
    with no_grad():
        outs = _outputs(fn(*inputs))
    cot = [rng.standard_normal(o.shape) for o in outs]

    def first(*xs: Tensor) -> tuple:
        with enable_grad():
            loss = _projected(fn, xs, cot)
            diff = [x for x in xs if isinstance(x, Tensor) and x.requires_grad]
            gs = _grad(loss, diff, create_graph=True, allow_unused=True)
        res = []
        for x, g in zip(diff, gs):
            res.append(g if g is not None else x * 0.0)
        return tuple(res)

    return gradcheck(first, inputs, eps=eps, atol=atol, rtol=rtol, raise_exception=raise_exception, seed=seed)
