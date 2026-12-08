"""First-order optimizers (update rules match PyTorch's implementations)."""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from .optimizer import Optimizer

__all__ = ["SGD", "Adam", "AdamW", "Adamax", "NAdam", "RAdam", "RMSprop", "Adagrad", "Adadelta", "Lion"]


def _check(lr: float, **named: float) -> None:
    if lr < 0.0:
        raise ValueError(f"Invalid learning rate: {lr}")
    for k, v in named.items():
        if v < 0.0:
            raise ValueError(f"Invalid {k} value: {v}")


def _decayed(g: Any, w: Any, weight_decay: float, out: Any) -> Any:
    """``g + weight_decay * w`` written into ``out`` (never into ``g``, which is the parameter's ``.grad``)."""
    np.multiply(w, weight_decay, out=out)
    out += g
    return out


class SGD(Optimizer):
    """Stochastic gradient descent with optional (Nesterov) momentum and weight decay."""

    def __init__(self, params: Iterable[Any], lr: float = 1e-3, momentum: float = 0.0, dampening: float = 0.0,
                 weight_decay: float = 0.0, nesterov: bool = False, maximize: bool = False) -> None:
        _check(lr, momentum=momentum, weight_decay=weight_decay)
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        super().__init__(params, dict(lr=lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay,
                                      nesterov=nesterov, maximize=maximize))

    def _update(self, p, g, state, group):
        tmp = self._scratch(p.data)
        if group["weight_decay"]:
            g = _decayed(g, p.data, group["weight_decay"], self._scratch(p.data, 1))
        mom = group["momentum"]
        if mom:
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = state["momentum_buffer"] = np.array(g, copy=True)
            else:
                buf *= mom
                np.multiply(g, 1.0 - group["dampening"], out=tmp)
                buf += tmp
            if group["nesterov"]:
                np.multiply(buf, mom, out=tmp)
                tmp += g
                g = tmp
            else:
                g = buf
        if g is not tmp:
            g = np.multiply(g, group["lr"], out=tmp)
        else:
            tmp *= group["lr"]
        p.data -= tmp


class Adam(Optimizer):
    """Adam (Kingma & Ba, 2015) with optional AMSGrad and L2 weight decay."""

    def __init__(self, params: Iterable[Any], lr: float = 1e-3, betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, amsgrad: bool = False, maximize: bool = False) -> None:
        _check(lr, eps=eps, weight_decay=weight_decay)
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                                      amsgrad=amsgrad, maximize=maximize))

    _decoupled = False

    def _update(self, p, g, state, group):
        b1, b2 = group["betas"]
        lr, wd = group["lr"], group["weight_decay"]
        if not state:
            state["step"] = 0
            state["exp_avg"] = np.zeros_like(p.data)
            state["exp_avg_sq"] = np.zeros_like(p.data)
            if group["amsgrad"]:
                state["max_exp_avg_sq"] = np.zeros_like(p.data)
        state["step"] += 1
        t = state["step"]
        if wd:
            if self._decoupled:
                p.data *= 1.0 - lr * wd
            else:
                g = _decayed(g, p.data, wd, self._scratch(p.data, 1))
        m, v = state["exp_avg"], state["exp_avg_sq"]
        tmp = self._scratch(p.data)
        m *= b1
        np.multiply(g, 1.0 - b1, out=tmp)
        m += tmp
        v *= b2
        np.multiply(g, g, out=tmp)
        tmp *= 1.0 - b2
        v += tmp
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t
        if group["amsgrad"]:
            vmax = state["max_exp_avg_sq"]
            np.maximum(vmax, v, out=vmax)
            v = vmax
        denom = np.sqrt(v, out=tmp)  # PyTorch's order: (sqrt(v) / sqrt(bc2) + eps), then m / denom * step
        denom /= math.sqrt(bc2)
        denom += group["eps"]
        np.divide(m, denom, out=tmp)
        tmp *= lr / bc1
        p.data -= tmp


class AdamW(Adam):
    """Adam with decoupled weight decay (Loshchilov & Hutter, 2019)."""

    _decoupled = True

    def __init__(self, params: Iterable[Any], lr: float = 1e-3, betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 1e-2, amsgrad: bool = False, maximize: bool = False) -> None:
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad, maximize)


class Adamax(Optimizer):
    def __init__(self, params: Iterable[Any], lr: float = 2e-3, betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0) -> None:
        _check(lr, eps=eps, weight_decay=weight_decay)
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))

    def _update(self, p, g, state, group):
        b1, b2 = group["betas"]
        if not state:
            state["step"] = 0
            state["exp_avg"] = np.zeros_like(p.data)
            state["exp_inf"] = np.zeros_like(p.data)
        state["step"] += 1
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p.data
        m, u = state["exp_avg"], state["exp_inf"]
        m *= b1
        m += (1.0 - b1) * g
        np.maximum(u * b2, np.abs(g) + group["eps"], out=u)
        p.data -= (group["lr"] / (1.0 - b1 ** state["step"])) * m / u


class NAdam(Optimizer):
    """Adam with Nesterov momentum and momentum decay (PyTorch's formulation)."""

    def __init__(self, params: Iterable[Any], lr: float = 2e-3, betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, momentum_decay: float = 4e-3) -> None:
        _check(lr, eps=eps, weight_decay=weight_decay)
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                                      momentum_decay=momentum_decay))

    def _update(self, p, g, state, group):
        b1, b2 = group["betas"]
        if not state:
            state["step"] = 0
            state["mu_product"] = 1.0
            state["exp_avg"] = np.zeros_like(p.data)
            state["exp_avg_sq"] = np.zeros_like(p.data)
        state["step"] += 1
        t = state["step"]
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p.data
        md = group["momentum_decay"]
        mu = b1 * (1.0 - 0.5 * 0.96 ** (t * md))
        mu_next = b1 * (1.0 - 0.5 * 0.96 ** ((t + 1) * md))
        state["mu_product"] *= mu
        mp = state["mu_product"]
        m, v = state["exp_avg"], state["exp_avg_sq"]
        m *= b1
        m += (1.0 - b1) * g
        v *= b2
        v += (1.0 - b2) * (g * g)
        denom = np.sqrt(v / (1.0 - b2 ** t)) + group["eps"]
        p.data -= group["lr"] * (1.0 - mu) / (1.0 - mp) * g / denom
        p.data -= group["lr"] * mu_next / (1.0 - mp * mu_next) * m / denom


class RAdam(Optimizer):
    """Rectified Adam (Liu et al., 2020)."""

    def __init__(self, params: Iterable[Any], lr: float = 1e-3, betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0) -> None:
        _check(lr, eps=eps, weight_decay=weight_decay)
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))

    def _update(self, p, g, state, group):
        b1, b2 = group["betas"]
        if not state:
            state["step"] = 0
            state["exp_avg"] = np.zeros_like(p.data)
            state["exp_avg_sq"] = np.zeros_like(p.data)
        state["step"] += 1
        t = state["step"]
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p.data
        m, v = state["exp_avg"], state["exp_avg_sq"]
        m *= b1
        m += (1.0 - b1) * g
        v *= b2
        v += (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1 ** t)
        rho_inf = 2.0 / (1.0 - b2) - 1.0
        rho_t = rho_inf - 2.0 * t * b2 ** t / (1.0 - b2 ** t)
        if rho_t > 5.0:
            r = math.sqrt((rho_t - 4) * (rho_t - 2) * rho_inf / ((rho_inf - 4) * (rho_inf - 2) * rho_t))
            adaptive = math.sqrt(1.0 - b2 ** t) / (np.sqrt(v) + group["eps"])
            p.data -= group["lr"] * m_hat * r * adaptive
        else:
            p.data -= group["lr"] * m_hat


class RMSprop(Optimizer):
    def __init__(self, params: Iterable[Any], lr: float = 1e-2, alpha: float = 0.99, eps: float = 1e-8,
                 weight_decay: float = 0.0, momentum: float = 0.0, centered: bool = False) -> None:
        _check(lr, alpha=alpha, eps=eps, weight_decay=weight_decay, momentum=momentum)
        super().__init__(params, dict(lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay, momentum=momentum,
                                      centered=centered))

    def _update(self, p, g, state, group):
        if not state:
            state["step"] = 0
            state["square_avg"] = np.zeros_like(p.data)
            if group["momentum"] > 0:
                state["momentum_buffer"] = np.zeros_like(p.data)
            if group["centered"]:
                state["grad_avg"] = np.zeros_like(p.data)
        state["step"] += 1
        if group["weight_decay"]:
            g = _decayed(g, p.data, group["weight_decay"], self._scratch(p.data, 1))
        a = group["alpha"]
        sq = state["square_avg"]
        tmp = self._scratch(p.data)
        sq *= a
        np.multiply(g, g, out=tmp)
        tmp *= 1.0 - a
        sq += tmp
        if group["centered"]:
            ga = state["grad_avg"]
            ga *= a
            np.multiply(g, 1.0 - a, out=tmp)
            ga += tmp
            avg = np.multiply(ga, ga, out=tmp)
            np.subtract(sq, avg, out=avg)
            np.maximum(avg, 0.0, out=avg)
            np.sqrt(avg, out=avg)
        else:
            avg = np.sqrt(sq, out=tmp)
        avg += group["eps"]
        np.divide(g, avg, out=avg)  # g / avg
        if group["momentum"] > 0:
            buf = state["momentum_buffer"]
            buf *= group["momentum"]
            buf += avg
            np.multiply(buf, group["lr"], out=avg)
        else:
            avg *= group["lr"]
        p.data -= avg


class Adagrad(Optimizer):
    def __init__(self, params: Iterable[Any], lr: float = 1e-2, lr_decay: float = 0.0, weight_decay: float = 0.0,
                 initial_accumulator_value: float = 0.0, eps: float = 1e-10) -> None:
        _check(lr, lr_decay=lr_decay, weight_decay=weight_decay, eps=eps)
        super().__init__(params, dict(lr=lr, lr_decay=lr_decay, weight_decay=weight_decay,
                                      initial_accumulator_value=initial_accumulator_value, eps=eps))

    def _update(self, p, g, state, group):
        if not state:
            state["step"] = 0
            state["sum"] = np.full_like(p.data, group["initial_accumulator_value"])
        state["step"] += 1
        if group["weight_decay"]:
            g = _decayed(g, p.data, group["weight_decay"], self._scratch(p.data, 1))
        clr = group["lr"] / (1.0 + (state["step"] - 1) * group["lr_decay"])
        tmp = self._scratch(p.data)
        state["sum"] += np.multiply(g, g, out=tmp)
        np.sqrt(state["sum"], out=tmp)
        tmp += group["eps"]
        np.divide(g, tmp, out=tmp)
        tmp *= clr
        p.data -= tmp


class Adadelta(Optimizer):
    def __init__(self, params: Iterable[Any], lr: float = 1.0, rho: float = 0.9, eps: float = 1e-6,
                 weight_decay: float = 0.0) -> None:
        _check(lr, rho=rho, eps=eps, weight_decay=weight_decay)
        super().__init__(params, dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay))

    def _update(self, p, g, state, group):
        if not state:
            state["step"] = 0
            state["square_avg"] = np.zeros_like(p.data)
            state["acc_delta"] = np.zeros_like(p.data)
        state["step"] += 1
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p.data
        rho, eps = group["rho"], group["eps"]
        sq, acc = state["square_avg"], state["acc_delta"]
        sq *= rho
        sq += (1.0 - rho) * (g * g)
        delta = np.sqrt(acc + eps) / np.sqrt(sq + eps) * g
        acc *= rho
        acc += (1.0 - rho) * (delta * delta)
        p.data -= group["lr"] * delta


class Lion(Optimizer):
    """EvoLved Sign Momentum (Chen et al., 2023): memory-light, sign-based updates."""

    def __init__(self, params: Iterable[Any], lr: float = 1e-4, betas: tuple = (0.9, 0.99),
                 weight_decay: float = 0.0) -> None:
        _check(lr, weight_decay=weight_decay)
        super().__init__(params, dict(lr=lr, betas=tuple(betas), weight_decay=weight_decay))

    def _update(self, p, g, state, group):
        b1, b2 = group["betas"]
        if not state:
            state["exp_avg"] = np.zeros_like(p.data)
        m = state["exp_avg"]
        if group["weight_decay"]:
            p.data *= 1.0 - group["lr"] * group["weight_decay"]
        tmp, tmp2 = self._scratch(p.data), self._scratch(p.data, 1)
        np.multiply(m, b1, out=tmp)
        np.multiply(g, 1.0 - b1, out=tmp2)
        tmp += tmp2
        np.sign(tmp, out=tmp)
        tmp *= group["lr"]
        p.data -= tmp
        m *= b2
        np.multiply(g, 1.0 - b2, out=tmp)
        m += tmp
