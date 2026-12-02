"""Differentiable ODE solvers (``ax.ode``).

``odeint(func, y0, t)`` integrates ``dy/dt = func(t, y)`` from ``t[0]`` and returns
``y`` at every time in ``t`` (shape ``(len(t), *y0.shape)``). ``y0`` can carry a
batch dimension. Methods:

* ``"dopri5"`` (default) — adaptive Dormand–Prince 5(4) with error control
  (``rtol``, ``atol``), Hairer's initial step selection and exact stops at the
  requested times;
* ``"rk4"``, ``"midpoint"``, ``"euler"`` — fixed step (``step_size``, default: the
  spacing of ``t``).

Gradients:

* ``odeint`` is differentiated by back-propagating through the solver's
  operations (exact gradients of the discrete solution; memory grows with the
  number of steps);
* ``odeint_adjoint(func, y0, t, params)`` uses the continuous adjoint method
  (Chen et al., 2018): the forward solve stores nothing, and the backward pass
  integrates the adjoint ODE, so memory is constant in the number of steps.
  Gradients agree with direct back-propagation up to the solver tolerance.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import ops as _ops
from ._state import enable_grad, no_grad
from ._tensor import Function, Tensor, _make

__all__ = ["odeint", "odeint_adjoint", "METHODS"]

METHODS = ("dopri5", "rk4", "midpoint", "euler")

# Dormand–Prince 5(4) Butcher tableau
_C = [0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0]
_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_B5 = [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0]
_B4 = [5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]


def _arr(v: Any) -> np.ndarray:
    return v.numpy() if isinstance(v, Tensor) else np.asarray(v)


def _lincomb(base: Any, coefs: Sequence[float], ks: Sequence[Any], h: float) -> Any:
    out = base
    for c, k in zip(coefs, ks):
        if c != 0.0:
            out = out + (h * c) * k
    return out


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def _initial_step(f: Callable, t0: float, y0: Any, f0: Any, direction: float, rtol: float, atol: float) -> float:
    """Hairer, Nørsett & Wanner's starting step heuristic."""
    y, fy = _arr(y0), _arr(f0)
    scale = atol + np.abs(y) * rtol
    d0, d1 = _rms(y / scale), _rms(fy / scale)
    h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
    y1 = y0 + (direction * h0) * f0
    f1 = f(t0 + direction * h0, y1)
    d2 = _rms((_arr(f1) - fy) / scale) / h0
    h1 = max(1e-6, h0 * 1e-3) if max(d1, d2) <= 1e-15 else (0.01 / max(d1, d2)) ** (1 / 5)
    return min(100 * h0, h1)


def _solve(f: Callable, y0: Any, ts: np.ndarray, method: str, rtol: float, atol: float,
           step_size: Optional[float], max_steps: int) -> list:
    """Generic solver over values supporting ``+`` and scalar ``*`` (tensors or arrays)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    out = [y0]
    if len(ts) == 1:
        return out
    direction = 1.0 if ts[-1] > ts[0] else -1.0
    if np.any(np.diff(ts) * direction <= 0):
        raise ValueError("t must be strictly monotonic")
    y, t = y0, float(ts[0])
    steps = 0
    if method != "dopri5":
        h_fixed = abs(step_size) if step_size else None
        for t_next in ts[1:]:
            t_next = float(t_next)
            span = abs(t_next - t)
            n = max(1, int(math.ceil(span / h_fixed - 1e-12))) if h_fixed else 1
            h = direction * span / n
            for _ in range(n):
                if method == "euler":
                    y = y + h * f(t, y)
                elif method == "midpoint":
                    k1 = f(t, y)
                    y = y + h * f(t + h / 2, y + (h / 2) * k1)
                else:  # rk4
                    k1 = f(t, y)
                    k2 = f(t + h / 2, y + (h / 2) * k1)
                    k3 = f(t + h / 2, y + (h / 2) * k2)
                    k4 = f(t + h, y + h * k3)
                    y = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
                t += h
                steps += 1
                if steps > max_steps:
                    raise RuntimeError(f"odeint exceeded max_steps={max_steps}")
            t = t_next
            out.append(y)
        return out
    k1 = f(t, y)
    h = step_size if step_size else _initial_step(f, t, y, k1, direction, rtol, atol)
    for t_next in ts[1:]:
        t_next = float(t_next)
        while direction * (t_next - t) > 1e-14 * max(1.0, abs(t_next)):
            h = min(abs(h), abs(t_next - t))
            hs = direction * h
            ks = [k1]
            for i in range(1, 7):
                yi = _lincomb(y, _A[i], ks, hs)
                ks.append(f(t + _C[i] * hs, yi))
            y5 = _lincomb(y, _B5[:6], ks[:6], hs)
            err = (hs * np.asarray(_B5) - hs * np.asarray(_B4)).tolist()
            err_val = sum(c * _arr(k) for c, k in zip(err, ks) if c != 0.0)
            scale = atol + rtol * np.maximum(np.abs(_arr(y)), np.abs(_arr(y5)))
            e = _rms(np.asarray(err_val) / scale)
            if not np.isfinite(e):
                raise FloatingPointError("odeint: non-finite values (the problem may be unstable or stiff)")
            steps += 1
            if steps > max_steps:
                raise RuntimeError(f"odeint exceeded max_steps={max_steps}; loosen rtol/atol or use a stiff solver")
            if e <= 1.0:
                t += hs
                y = y5
                k1 = ks[6]  # first-same-as-last
            factor = 10.0 if e == 0 else min(10.0, max(0.2, 0.9 * e ** -0.2))
            h = h * factor
            if h < 1e-12 * max(1.0, abs(t)):
                raise RuntimeError("odeint: step size underflow (the problem may be stiff)")
        t = t_next
        out.append(y)
    return out


def odeint(func: Callable[..., Any], y0: Any, t: Any, method: str = "dopri5", rtol: float = 1e-6,
           atol: float = 1e-8, step_size: Optional[float] = None, max_steps: int = 100_000,
           args: tuple = ()) -> Tensor:
    """Solve ``dy/dt = func(t, y, *args)``; returns ``y`` at every time in ``t`` (differentiable)."""
    y0 = y0 if isinstance(y0, Tensor) else _ops.tensor(y0)
    ts = np.asarray(_arr(t), dtype=np.float64).reshape(-1)

    def f(tt: float, y: Tensor) -> Tensor:
        dy = func(tt, y, *args)
        if not isinstance(dy, Tensor):
            dy = _ops.tensor(dy)
        if dy.shape != y.shape:
            raise ValueError(f"func returned shape {dy.shape}, expected {y.shape}")
        return dy

    return _ops.stack(_solve(f, y0, ts, method, rtol, atol, step_size, max_steps), axis=0)


# --------------------------------------------------------------------------- #
# adjoint method
# --------------------------------------------------------------------------- #
class _OdeAdjoint(Function):
    differentiable = True

    @staticmethod
    def forward(ctx, y0, *params, func, ts, opts):
        def f(tt: float, y: np.ndarray) -> np.ndarray:
            with no_grad():
                return func(tt, _make(y)).numpy()

        sol = _solve(f, y0, ts, **opts)
        ctx.solution = sol
        return np.stack(sol)

    @staticmethod
    def backward(ctx, g):
        from .autograd import grad as _grad

        y0, *params = ctx.inputs
        func, ts, opts = ctx.attrs["func"], ctx.attrs["ts"], ctx.attrs["opts"]
        sol = getattr(ctx, "solution", None)
        g = g.numpy()
        shape, size = y0.shape, int(np.prod(y0.shape))
        p_sizes = [int(np.prod(p.shape)) for p in params]

        def unpack(z: np.ndarray):
            y = z[:size].reshape(shape)
            a = z[size:2 * size].reshape(shape)
            return y, a

        def aug(tt: float, z: np.ndarray) -> np.ndarray:
            y, a = unpack(z)
            with enable_grad():
                yt = _make(np.array(y))
                yt.requires_grad_(True)
                fy = func(tt, yt)
                ins = [yt] + list(params)
                vjps = _grad(fy, ins, grad_outputs=_make(a), allow_unused=True)
            parts = [fy.numpy().ravel()]
            for v, inp in zip(vjps, ins):
                parts.append(-(np.zeros(inp.shape) if v is None else v.numpy()).ravel())
            return np.concatenate(parts).astype(z.dtype)

        y_t = sol[-1] if sol is not None else None
        a = g[-1].copy()
        p_adj = np.zeros(sum(p_sizes), dtype=g.dtype)
        for i in range(len(ts) - 1, 0, -1):
            z = np.concatenate([np.asarray(y_t).ravel(), a.ravel(), p_adj])
            z = _solve(aug, z, np.array([ts[i], ts[i - 1]]), **opts)[-1]
            y_t = sol[i - 1] if sol is not None else z[:size].reshape(shape)
            a = z[size:2 * size].reshape(shape) + g[i - 1]
            p_adj = z[2 * size:]
        grads = [_make(a.astype(y0.dtype))]
        off = 0
        for p, n in zip(params, p_sizes):
            grads.append(_make(p_adj[off:off + n].reshape(p.shape).astype(p.dtype)))
            off += n
        return tuple(grads)


def odeint_adjoint(func: Callable[[float, Tensor], Tensor], y0: Any, t: Any, params: Sequence[Tensor] = (),
                   method: str = "dopri5", rtol: float = 1e-6, atol: float = 1e-8,
                   step_size: Optional[float] = None, max_steps: int = 100_000) -> Tensor:
    """Like :func:`odeint`, with gradients for ``y0`` and ``params`` from the adjoint ODE.

    ``params`` lists every tensor ``func`` depends on that needs a gradient (e.g.
    ``list(model.parameters())``); tensors not listed get no gradient. Second-order
    gradients are not supported through the adjoint solve.
    """
    y0 = y0 if isinstance(y0, Tensor) else _ops.tensor(y0)
    ts = np.asarray(_arr(t), dtype=np.float64).reshape(-1)
    opts = {"method": method, "rtol": rtol, "atol": atol, "step_size": step_size, "max_steps": max_steps}
    return _OdeAdjoint.apply(y0, *params, func=func, ts=ts, opts=opts)
