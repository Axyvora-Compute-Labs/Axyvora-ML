"""Differentially private training: DP-SGD with Rényi-DP accounting (``ax.privacy``).

DP-SGD (Abadi et al., 2016) makes each training step a *sampled Gaussian
mechanism*:

1. sample a batch with **Poisson sampling** (every example independently with
   probability ``q``; use :class:`PoissonSampler`) — the privacy analysis below
   assumes it;
2. compute **per-example gradients** (batched ``vmap(grad(...))``);
3. **clip** each example's gradient to L2 norm ``max_grad_norm`` (``C``);
4. sum, add Gaussian noise ``N(0, (sigma * C)^2)`` and divide by the *expected*
   batch size ``q * N``.

:class:`RDPAccountant` tracks the Rényi-DP of the composed steps with the
analysis of Mironov, Talwar & Zhang (2019) for the subsampled Gaussian mechanism
and converts it to ``(epsilon, delta)`` with the conversion of Balle et al.
(2020). The numbers match Opacus' RDP accountant (tested). They are guarantees
only if training really uses Poisson sampling, per-example clipping, the
recorded noise multiplier and sample rate, and nothing else touches the data —
e.g. data-dependent hyper-parameter tuning is not accounted for. Models with
BatchNorm (which mixes examples) are rejected.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from ._tensor import Tensor, _make
from .data.dataset import Sampler
from .func import functional_call, grad, vmap

__all__ = ["DEFAULT_ORDERS", "compute_rdp", "rdp_to_epsilon", "RDPAccountant", "get_noise_multiplier",
           "per_sample_gradients", "clip_per_sample", "DPOptimizer", "PoissonSampler"]

DEFAULT_ORDERS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))


# --------------------------------------------------------------------------- #
# Rényi-DP of the sampled Gaussian mechanism
# --------------------------------------------------------------------------- #
def _log_add(a: float, b: float) -> float:
    lo, hi = min(a, b), max(a, b)
    if lo == -math.inf:
        return hi
    return math.log1p(math.exp(lo - hi)) + hi


def _log_sub(a: float, b: float) -> float:
    if a < b:
        raise ValueError("log_sub: negative result")
    if b == -math.inf:
        return a
    if a == b:
        return -math.inf
    try:
        return math.log(math.expm1(a - b)) + b
    except OverflowError:
        return a


def _log_erfc(x: float) -> float:
    if x < 25.0:
        v = math.erfc(x)
        if v > 0:
            return math.log(v)
    # asymptotic expansion: erfc(x) ~ exp(-x^2) / (x sqrt(pi)) * (1 - 1/(2x^2) + 3/(4x^4) - 15/(8x^6))
    x2 = x * x
    return -x2 - math.log(x * math.sqrt(math.pi)) + math.log1p(-1 / (2 * x2) + 3 / (4 * x2 * x2) - 15 / (8 * x2 ** 3))


def _binom(a: float, i: int) -> float:
    out = 1.0
    for k in range(i):
        out *= (a - k) / (k + 1)
    return out


def _log_a_int(q: float, sigma: float, alpha: int) -> float:
    log_a = -math.inf
    for i in range(alpha + 1):
        coef = math.log(math.comb(alpha, i)) + i * math.log(q) + (alpha - i) * math.log(1 - q)
        log_a = _log_add(log_a, coef + (i * i - i) / (2 * sigma ** 2))
    return log_a


def _log_a_frac(q: float, sigma: float, alpha: float) -> float:
    log_a0 = log_a1 = -math.inf
    z0 = sigma ** 2 * math.log(1 / q - 1) + 0.5
    i = 0
    while True:
        coef = _binom(alpha, i)
        log_coef = math.log(abs(coef))
        j = alpha - i
        log_t0 = log_coef + i * math.log(q) + j * math.log(1 - q)
        log_t1 = log_coef + j * math.log(q) + i * math.log(1 - q)
        log_e0 = math.log(0.5) + _log_erfc((i - z0) / (math.sqrt(2) * sigma))
        log_e1 = math.log(0.5) + _log_erfc((z0 - j) / (math.sqrt(2) * sigma))
        log_s0 = log_t0 + (i * i - i) / (2 * sigma ** 2) + log_e0
        log_s1 = log_t1 + (j * j - j) / (2 * sigma ** 2) + log_e1
        if coef > 0:
            log_a0, log_a1 = _log_add(log_a0, log_s0), _log_add(log_a1, log_s1)
        else:
            log_a0, log_a1 = _log_sub(log_a0, log_s0), _log_sub(log_a1, log_s1)
        i += 1
        if max(log_s0, log_s1) < -30:
            return _log_add(log_a0, log_a1)


def _rdp_single(q: float, sigma: float, alpha: float) -> float:
    if q == 0:
        return 0.0
    if sigma == 0:
        return math.inf
    if q == 1.0:
        return alpha / (2 * sigma ** 2)
    if math.isinf(alpha):
        return math.inf
    log_a = _log_a_int(q, sigma, int(alpha)) if float(alpha).is_integer() else _log_a_frac(q, sigma, alpha)
    return log_a / (alpha - 1)


def compute_rdp(sample_rate: float, noise_multiplier: float, steps: int,
                orders: Sequence[float] = DEFAULT_ORDERS) -> np.ndarray:
    """RDP at each order of ``steps`` compositions of the sampled Gaussian mechanism."""
    if not 0 <= sample_rate <= 1:
        raise ValueError("sample_rate must be in [0, 1]")
    if noise_multiplier < 0:
        raise ValueError("noise_multiplier must be >= 0")
    return np.array([_rdp_single(sample_rate, noise_multiplier, a) for a in orders]) * steps


def rdp_to_epsilon(rdp: Sequence[float], delta: float, orders: Sequence[float] = DEFAULT_ORDERS) -> tuple[float, float]:
    """``(epsilon, best order)`` for ``delta`` (Balle et al., 2020 conversion)."""
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    a, r = np.atleast_1d(np.asarray(orders, dtype=np.float64)), np.atleast_1d(np.asarray(rdp, dtype=np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        eps = r - (np.log(delta) + np.log(a)) / (a - 1) + np.log((a - 1) / a)
    if np.isnan(eps).all():
        return math.inf, math.nan
    k = int(np.nanargmin(eps))
    return float(eps[k]), float(a[k])


class RDPAccountant:
    """Accumulates the privacy loss of DP-SGD steps (possibly with changing noise / sample rate)."""

    def __init__(self, orders: Sequence[float] = DEFAULT_ORDERS) -> None:
        self.orders = list(orders)
        self.history: list[list] = []  # [noise_multiplier, sample_rate, steps]

    def step(self, noise_multiplier: float, sample_rate: float, steps: int = 1) -> None:
        if self.history and self.history[-1][:2] == [noise_multiplier, sample_rate]:
            self.history[-1][2] += steps
        else:
            self.history.append([noise_multiplier, sample_rate, steps])

    @property
    def steps(self) -> int:
        return int(sum(h[2] for h in self.history))

    def get_epsilon(self, delta: float) -> float:
        if not self.history:
            return 0.0
        rdp = sum(compute_rdp(q, s, n, self.orders) for s, q, n in self.history)
        return rdp_to_epsilon(rdp, delta, self.orders)[0]

    def state_dict(self) -> dict:
        return {"history": [list(h) for h in self.history], "orders": self.orders}

    def load_state_dict(self, state: dict) -> None:
        self.history = [list(h) for h in state["history"]]
        self.orders = list(state["orders"])


def get_noise_multiplier(target_epsilon: float, delta: float, sample_rate: float, steps: int,
                         orders: Sequence[float] = DEFAULT_ORDERS, epsilon_tolerance: float = 0.01) -> float:
    """Smallest noise multiplier reaching ``target_epsilon`` after ``steps`` steps (bisection)."""
    if target_epsilon <= 0:
        raise ValueError("target_epsilon must be > 0")

    def eps(sigma: float) -> float:
        return rdp_to_epsilon(compute_rdp(sample_rate, sigma, steps, orders), delta, orders)[0]

    lo, hi = 0.0, 10.0
    while eps(hi) > target_epsilon:
        hi *= 2
        if hi > 1e6:
            raise ValueError("target_epsilon is not reachable")
    while target_epsilon - eps(hi) > epsilon_tolerance:
        mid = (lo + hi) / 2
        if eps(mid) < target_epsilon:
            hi = mid
        else:
            lo = mid
    return hi


# --------------------------------------------------------------------------- #
# per-example gradients, clipping, DP optimizer
# --------------------------------------------------------------------------- #
def per_sample_gradients(model: Any, loss_fn: Callable, x: Any, y: Any) -> dict[str, Tensor]:
    """``{parameter name: (batch, *shape)}`` gradients of ``loss_fn(model(x_i), y_i)`` for every example."""
    params = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}

    def loss(p: dict, xi: Tensor, yi: Tensor) -> Tensor:
        return loss_fn(functional_call(model, p, (xi[None],)), yi[None])

    xs = x if isinstance(x, Tensor) else _make(np.asarray(x))
    ys = y if isinstance(y, Tensor) else _make(np.asarray(y))
    return vmap(grad(loss), in_axes=(None, 0, 0))(params, xs, ys)


def clip_per_sample(grads: dict[str, Tensor], max_norm: float) -> tuple[dict[str, Tensor], np.ndarray]:
    """Scale every example's gradient (over all parameters) to L2 norm <= ``max_norm``; returns (clipped, norms)."""
    sq = None
    for g in grads.values():
        s = (g.numpy().reshape(g.shape[0], -1).astype(np.float64) ** 2).sum(axis=1)
        sq = s if sq is None else sq + s
    norms = np.sqrt(sq)
    factor = np.minimum(1.0, max_norm / (norms + 1e-6))
    out = {k: g * _make(factor.reshape((-1,) + (1,) * (g.ndim - 1)).astype(g.dtype)) for k, g in grads.items()}
    return out, norms


class PoissonSampler(Sampler):
    """Batch sampler: each step includes every example independently with probability ``sample_rate``.

    Batches have random size (possibly empty). ``steps`` batches are produced per
    epoch (default ``round(1 / sample_rate)``, one pass in expectation).
    """

    def __init__(self, num_samples: int, sample_rate: float, steps: Optional[int] = None,
                 seed: Optional[int] = None) -> None:
        if not 0 < sample_rate <= 1:
            raise ValueError("sample_rate must be in (0, 1]")
        self.n, self.q = int(num_samples), float(sample_rate)
        self.steps = int(steps) if steps is not None else max(1, round(1 / self.q))
        self._rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.steps):
            yield np.flatnonzero(self._rng.random(self.n) < self.q).tolist()

    def __len__(self) -> int:
        return self.steps


class DPOptimizer:
    """DP-SGD wrapper around any Axyvora optimizer (see module docstring).

    Example::

        sampler = PoissonSampler(len(dataset), sample_rate=256 / len(dataset), seed=0)
        dp = DPOptimizer(model, ax.optim.SGD(model.parameters(), lr=0.1), noise_multiplier=1.1,
                         max_grad_norm=1.0, sample_rate=sampler.q, num_samples=len(dataset))
        for idx in sampler:
            dp.step(F.cross_entropy, x[idx], y[idx])
        print(dp.epsilon(delta=1e-5))
    """

    def __init__(self, model: Any, optimizer: Any, noise_multiplier: float, max_grad_norm: float,
                 sample_rate: float, num_samples: int, accountant: Optional[RDPAccountant] = None,
                 seed: Optional[int] = None) -> None:
        from .nn.modules.layers import _BatchNorm

        bad = [n for n, m in model.named_modules() if isinstance(m, _BatchNorm)]
        if bad:
            raise ValueError(f"BatchNorm layers mix examples and break per-example privacy: {bad}; use GroupNorm "
                             "or LayerNorm")
        if max_grad_norm <= 0 or noise_multiplier < 0:
            raise ValueError("need max_grad_norm > 0 and noise_multiplier >= 0")
        self.model, self.optimizer = model, optimizer
        self.noise_multiplier, self.max_grad_norm = float(noise_multiplier), float(max_grad_norm)
        self.sample_rate, self.num_samples = float(sample_rate), int(num_samples)
        self.expected_batch_size = self.sample_rate * self.num_samples
        self.accountant = accountant or RDPAccountant()
        self._rng = np.random.default_rng(seed)
        self.last_norms: Optional[np.ndarray] = None

    def privatize(self, loss_fn: Callable, x: Any, y: Any) -> dict[str, np.ndarray]:
        """Noisy, clipped average gradient for the batch ``(x, y)`` (also used by :meth:`step`)."""
        params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        n = len(x)
        if n:
            clipped, norms = clip_per_sample(per_sample_gradients(self.model, loss_fn, x, y), self.max_grad_norm)
            sums = {k: g.numpy().sum(axis=0) for k, g in clipped.items()}
            self.last_norms = norms
        else:  # empty Poisson batch: the step still releases noise
            sums = {k: np.zeros(p.shape, p.dtype) for k, p in params.items()}
            self.last_norms = np.zeros(0)
        std = self.noise_multiplier * self.max_grad_norm
        return {k: ((s + self._rng.normal(0.0, std, s.shape)) / self.expected_batch_size).astype(params[k].dtype)
                for k, s in sums.items()}

    def step(self, loss_fn: Callable, x: Any, y: Any) -> None:
        noisy = self.privatize(loss_fn, x, y)
        for name, p in self.model.named_parameters():
            if name in noisy:
                p.grad = _make(noisy[name])
        self.optimizer.step()
        self.accountant.step(self.noise_multiplier, self.sample_rate)

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()

    def epsilon(self, delta: float) -> float:
        """Privacy spent so far: epsilon for the given ``delta``."""
        return self.accountant.get_epsilon(delta)
