"""Gradient-based minimisation with automatic differentiation on any differentiable backend.

``minimize(f, x0)`` takes gradients with :func:`axyvora.numeric.value_and_grad`: JAX for a JAX
``x0``, Axyvora autograd for a NumPy one. Methods:

* ``"lbfgs"`` (default): SciPy's L-BFGS-B. SciPy works on float64 NumPy vectors, so for JAX inputs
  every step converts the point to JAX and the gradient back (explicitly, inside this function).
* ``"adam"`` and ``"gd"``: first-order steps computed with the inputs' own array namespace, so JAX
  arrays stay JAX arrays throughout.

>>> def rosen(p):
...     xp = array_namespace(p)
...     return xp.sum(100 * (p[1:] - p[:-1] ** 2) ** 2 + (1 - p[:-1]) ** 2)
>>> minimize(rosen, np.zeros(4)).x.round(4)
array([1., 1., 1., 1.])
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional

import numpy as np

from ._base import BackendUnavailable, install_hint
from ._convert import array_namespace, to_backend
from ._detect import backend_of
from ._transforms import value_and_grad

__all__ = ["minimize", "OptimizeResult"]


class OptimizeResult(NamedTuple):
    """The outcome of :func:`minimize`."""

    #: the minimiser, in the family of ``x0``
    x: Any
    fun: float
    #: Euclidean norm of the gradient at ``x``
    grad_norm: float
    nit: int
    success: bool
    message: str
    method: str
    #: ``"jax"`` or ``"axyvora"``: what computed the gradients
    engine: str


def _norm(g: Any) -> float:
    return float(np.sqrt(np.sum(np.square(np.asarray(g, dtype=np.float64)))))


def minimize(fun: Callable, x0: Any, *, method: str = "lbfgs", maxiter: int = 1000, tol: float = 1e-6,
             learning_rate: float = 1e-2, callback: Optional[Callable] = None) -> OptimizeResult:
    """Minimise the scalar function ``fun`` starting from ``x0`` (NumPy or JAX array).

    ``fun`` must compute with ``array_namespace(x)`` (see :func:`axyvora.numeric.grad`). Stops when
    the gradient norm falls below ``tol`` or after ``maxiter`` iterations. ``callback(x)`` runs
    after each iteration.
    """
    family = backend_of(x0) or "numpy"
    if family not in ("numpy", "jax"):
        raise TypeError(f"minimize works from NumPy or JAX starting points, not {family}")
    engine = "jax" if family == "jax" else "axyvora"
    x0 = np.asarray(x0, dtype=np.float64) if family == "numpy" else x0
    vg = value_and_grad(fun)
    if method == "lbfgs":
        try:
            from scipy.optimize import minimize as scipy_minimize
        except ImportError as e:
            raise BackendUnavailable(f"method='lbfgs' needs SciPy: {install_hint('cpu')}") from e
        shape, dtype = x0.shape, x0.dtype

        def objective(flat: np.ndarray) -> tuple:
            point = flat.reshape(shape)
            if family == "jax":
                point = to_backend(point.astype(dtype), "jax")
            value, g = vg(point)
            # a writable copy: older SciPy (1.9) writes into the gradient it is given, and a JAX
            # array's NumPy view is read-only
            return float(value), np.array(to_backend(g, "numpy"), dtype=np.float64).ravel()

        cb = (lambda flat: callback(flat.reshape(shape))) if callback else None
        res = scipy_minimize(objective, np.asarray(to_backend(x0, "numpy"), dtype=np.float64).ravel(), jac=True,
                             method="L-BFGS-B", callback=cb, options={"maxiter": maxiter, "gtol": tol})
        x = res.x.reshape(shape)
        if family == "jax":
            x = to_backend(x.astype(dtype), "jax")
        value, g = vg(x)
        return OptimizeResult(x, float(value), _norm(to_backend(g, "numpy")), int(res.nit), bool(res.success),
                              str(res.message), method, engine)
    if method not in ("adam", "gd"):
        raise ValueError(f"method must be 'lbfgs', 'adam' or 'gd', not {method!r}")
    xp = array_namespace(x0)
    x = x0
    m = v = xp.zeros_like(x0)
    b1, b2, eps = 0.9, 0.999, 1e-8
    value, g, gnorm = None, None, float("inf")
    nit = 0
    for nit in range(1, maxiter + 1):
        value, g = vg(x)
        gnorm = _norm(to_backend(g, "numpy"))
        if gnorm < tol:
            break
        if method == "gd":
            x = x - learning_rate * g
        else:
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            x = x - learning_rate * (m / (1 - b1 ** nit)) / (xp.sqrt(v / (1 - b2 ** nit)) + eps)
        if callback:
            callback(x)
    else:
        value, g = vg(x)
        gnorm = _norm(to_backend(g, "numpy"))
    success = gnorm < tol
    message = "gradient norm below tol" if success else f"stopped after maxiter={maxiter} iterations"
    return OptimizeResult(x, float(value), gnorm, nit, success, message, method, engine)
