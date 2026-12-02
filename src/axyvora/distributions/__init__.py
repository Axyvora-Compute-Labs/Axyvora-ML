"""Probability distributions (``ax.distributions``).

Every distribution is built from differentiable tensor operations, so
``log_prob``, ``entropy`` and the reparameterised ``rsample`` carry gradients to
their parameters — the building blocks of VAEs, normalising flows, Bayesian
neural networks and policy-gradient RL.

    d = ax.distributions.Normal(mu, sigma)
    z = d.rsample((8,))                  # differentiable w.r.t. mu and sigma
    loss = -d.log_prob(x).sum() + ax.distributions.kl_divergence(d, prior).sum()

Sampling uses the global RNG, or a functional PRNG key (``sample(shape, key=k)``).
Conventions follow ``torch.distributions``: ``batch_shape`` (independent
distributions) and ``event_shape`` (the shape of one draw); ``log_prob`` sums over
event dimensions only.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from .. import ops as _ops
from .. import random as _random
from .._tensor import Tensor
from ..nn import functional as F

__all__ = ["Distribution", "Normal", "LogNormal", "Bernoulli", "Categorical", "Uniform", "Exponential", "Laplace",
           "MultivariateNormal", "Independent", "kl_divergence", "register_kl"]

_LOG_2PI = math.log(2 * math.pi)


def _t(x: Any) -> Tensor:
    t = x if isinstance(x, Tensor) else _ops.tensor(x)
    return t if t.dtype.kind == "f" else t.astype(np.float32)


def _shape(s: Any) -> tuple:
    if s is None:
        return ()
    return (int(s),) if isinstance(s, (int, np.integer)) else tuple(int(v) for v in s)


class Distribution:
    has_rsample = False

    def __init__(self, batch_shape: Sequence[int] = (), event_shape: Sequence[int] = (),
                 validate_args: bool = True) -> None:
        self.batch_shape, self.event_shape = tuple(batch_shape), tuple(event_shape)
        self.validate_args = validate_args

    # -- sampling ------------------------------------------------------------ #
    def _extended(self, sample_shape: Any) -> tuple:
        return _shape(sample_shape) + self.batch_shape + self.event_shape

    def rsample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} has no reparameterised sampler")

    def sample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        """Draw samples (no gradient)."""
        return self.rsample(sample_shape, key).detach()

    # -- densities ------------------------------------------------------------ #
    def log_prob(self, value: Any) -> Tensor:
        raise NotImplementedError

    def prob(self, value: Any) -> Tensor:
        return self.log_prob(value).exp()

    def entropy(self) -> Tensor:
        raise NotImplementedError

    @property
    def mean(self) -> Tensor:
        raise NotImplementedError

    @property
    def variance(self) -> Tensor:
        raise NotImplementedError

    @property
    def stddev(self) -> Tensor:
        return self.variance.sqrt()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(batch_shape={self.batch_shape}, event_shape={self.event_shape})"


def _broadcast(*params: Any) -> list[Tensor]:
    ts = [_t(p) for p in params]
    shape = np.broadcast_shapes(*[t.shape for t in ts])
    return [t if t.shape == shape else _ops.broadcast_to(t, shape) for t in ts]


# --------------------------------------------------------------------------- #
# univariate
# --------------------------------------------------------------------------- #
class Normal(Distribution):
    has_rsample = True

    def __init__(self, loc: Any, scale: Any, validate_args: bool = True) -> None:
        self.loc, self.scale = _broadcast(loc, scale)
        if validate_args and not np.all(self.scale.numpy() > 0):
            raise ValueError("Normal scale must be positive")
        super().__init__(self.loc.shape, (), validate_args)

    def rsample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        eps = _random.normal(key, self._extended(sample_shape), dtype=self.loc.dtype)
        return self.loc + self.scale * eps

    def log_prob(self, value: Any) -> Tensor:
        v = _t(value)
        z = (v - self.loc) / self.scale
        return -0.5 * z * z - self.scale.log() - 0.5 * _LOG_2PI

    def cdf(self, value: Any) -> Tensor:
        return 0.5 * (1 + _ops.erf((_t(value) - self.loc) / (self.scale * math.sqrt(2))))

    def entropy(self) -> Tensor:
        return 0.5 + 0.5 * _LOG_2PI + self.scale.log()

    @property
    def mean(self) -> Tensor:
        return self.loc

    @property
    def variance(self) -> Tensor:
        return self.scale * self.scale


class LogNormal(Distribution):
    """``exp(X)`` with ``X ~ Normal(loc, scale)``."""

    has_rsample = True

    def __init__(self, loc: Any, scale: Any, validate_args: bool = True) -> None:
        self.base = Normal(loc, scale, validate_args)
        self.loc, self.scale = self.base.loc, self.base.scale
        super().__init__(self.loc.shape, (), validate_args)

    def rsample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        return self.base.rsample(sample_shape, key).exp()

    def log_prob(self, value: Any) -> Tensor:
        v = _t(value)
        lv = v.log()
        return self.base.log_prob(lv) - lv

    def entropy(self) -> Tensor:
        return self.base.entropy() + self.loc

    @property
    def mean(self) -> Tensor:
        return (self.loc + 0.5 * self.scale * self.scale).exp()

    @property
    def variance(self) -> Tensor:
        s2 = self.scale * self.scale
        return (s2.exp() - 1) * (2 * self.loc + s2).exp()


class Uniform(Distribution):
    has_rsample = True

    def __init__(self, low: Any, high: Any, validate_args: bool = True) -> None:
        self.low, self.high = _broadcast(low, high)
        if validate_args and not np.all(self.high.numpy() > self.low.numpy()):
            raise ValueError("Uniform requires low < high")
        super().__init__(self.low.shape, (), validate_args)

    def rsample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        u = _random.uniform(key, self._extended(sample_shape), dtype=self.low.dtype)
        return self.low + (self.high - self.low) * u

    def log_prob(self, value: Any) -> Tensor:
        v = _t(value)
        inside = _ops.logical_and(v >= self.low, v < self.high)
        lp = -(self.high - self.low).log()
        return _ops.where(inside, lp, float("-inf"))

    def cdf(self, value: Any) -> Tensor:
        return _ops.clip((_t(value) - self.low) / (self.high - self.low), 0.0, 1.0)

    def entropy(self) -> Tensor:
        return (self.high - self.low).log()

    @property
    def mean(self) -> Tensor:
        return 0.5 * (self.low + self.high)

    @property
    def variance(self) -> Tensor:
        w = self.high - self.low
        return w * w / 12.0


class Exponential(Distribution):
    has_rsample = True

    def __init__(self, rate: Any, validate_args: bool = True) -> None:
        self.rate = _t(rate)
        if validate_args and not np.all(self.rate.numpy() > 0):
            raise ValueError("Exponential rate must be positive")
        super().__init__(self.rate.shape, (), validate_args)

    def rsample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        u = _random.uniform(key, self._extended(sample_shape), dtype=self.rate.dtype)
        return -(1.0 - u).log() / self.rate

    def log_prob(self, value: Any) -> Tensor:
        v = _t(value)
        return _ops.where(v >= 0, self.rate.log() - self.rate * v, float("-inf"))

    def cdf(self, value: Any) -> Tensor:
        v = _t(value)
        return _ops.where(v >= 0, 1 - (-self.rate * v).exp(), 0.0)

    def entropy(self) -> Tensor:
        return 1.0 - self.rate.log()

    @property
    def mean(self) -> Tensor:
        return self.rate.reciprocal()

    @property
    def variance(self) -> Tensor:
        return (self.rate * self.rate).reciprocal()


class Laplace(Distribution):
    has_rsample = True

    def __init__(self, loc: Any, scale: Any, validate_args: bool = True) -> None:
        self.loc, self.scale = _broadcast(loc, scale)
        if validate_args and not np.all(self.scale.numpy() > 0):
            raise ValueError("Laplace scale must be positive")
        super().__init__(self.loc.shape, (), validate_args)

    def rsample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        u = _random.uniform(key, self._extended(sample_shape), dtype=self.loc.dtype, minval=-0.5 + 1e-7,
                            maxval=0.5)
        return self.loc - self.scale * _ops.sign(u) * (1 - 2 * u.abs()).log()

    def log_prob(self, value: Any) -> Tensor:
        return -(2 * self.scale).log() - (_t(value) - self.loc).abs() / self.scale

    def entropy(self) -> Tensor:
        return 1 + (2 * self.scale).log()

    @property
    def mean(self) -> Tensor:
        return self.loc

    @property
    def variance(self) -> Tensor:
        return 2 * self.scale * self.scale


# --------------------------------------------------------------------------- #
# discrete
# --------------------------------------------------------------------------- #
class Bernoulli(Distribution):
    """Parameterised by ``probs`` or (numerically safer) ``logits``."""

    def __init__(self, probs: Any = None, logits: Any = None, validate_args: bool = True) -> None:
        if (probs is None) == (logits is None):
            raise ValueError("pass exactly one of probs or logits")
        if logits is not None:
            self.logits = _t(logits)
            self.probs = self.logits.sigmoid()
        else:
            self.probs = _t(probs)
            p = self.probs.numpy()
            if validate_args and not np.all((p >= 0) & (p <= 1)):
                raise ValueError("Bernoulli probs must be in [0, 1]")
            eps = float(np.finfo(self.probs.dtype).eps)
            pc = _ops.clip(self.probs, eps, 1 - eps)
            self.logits = pc.log() - (1 - pc).log()
        super().__init__(self.probs.shape, (), validate_args)

    def sample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        u = _random.uniform(key, self._extended(sample_shape), dtype=self.probs.dtype)
        return (u < self.probs.detach()).astype(self.probs.dtype)

    def log_prob(self, value: Any) -> Tensor:
        v = _t(value)
        # -BCE with logits: v * logits - softplus(logits)
        return v * self.logits - F.softplus(self.logits)

    def entropy(self) -> Tensor:
        return F.softplus(self.logits) - self.probs * self.logits

    @property
    def mean(self) -> Tensor:
        return self.probs

    @property
    def variance(self) -> Tensor:
        return self.probs * (1 - self.probs)


class Categorical(Distribution):
    """Over ``K`` classes (last axis of ``probs`` / ``logits``); samples are int64 class indices."""

    def __init__(self, probs: Any = None, logits: Any = None, validate_args: bool = True) -> None:
        if (probs is None) == (logits is None):
            raise ValueError("pass exactly one of probs or logits")
        if logits is not None:
            self.logits = F.log_softmax(_t(logits), axis=-1)
        else:
            p = _t(probs)
            if validate_args and (np.any(p.numpy() < 0) or p.shape[-1] < 1):
                raise ValueError("Categorical probs must be non-negative")
            self.logits = (p / p.sum(axis=-1, keepdims=True)).log()
        self.probs = self.logits.exp()
        self.num_classes = self.logits.shape[-1]
        super().__init__(self.logits.shape[:-1], (), validate_args)

    def sample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        shape = _shape(sample_shape) + self.batch_shape + (self.num_classes,)
        g = -(-(_random.uniform(key, shape, dtype=self.logits.dtype, minval=1e-12, maxval=1.0)).log()).log()
        return _ops.argmax(self.logits.detach() + g, axis=-1)

    def log_prob(self, value: Any) -> Tensor:
        v = _ops.as_tensor(value).astype(np.int64)
        logits = self.logits
        shape = np.broadcast_shapes(v.shape, logits.shape[:-1])
        if logits.shape[:-1] != shape:
            logits = _ops.broadcast_to(logits, shape + (self.num_classes,))
        if v.shape != shape:
            v = _ops.broadcast_to(v, shape)
        return _ops.take_along_axis(logits, v[..., None], axis=-1)[..., 0]

    def entropy(self) -> Tensor:
        p = self.probs
        return -(p * _ops.where(p > 0, self.logits, 0.0)).sum(axis=-1)

    @property
    def mean(self) -> Tensor:
        raise NotImplementedError("the mean of a categorical distribution is not defined")

    @property
    def variance(self) -> Tensor:
        raise NotImplementedError("the variance of a categorical distribution is not defined")


# --------------------------------------------------------------------------- #
# multivariate / wrappers
# --------------------------------------------------------------------------- #
class MultivariateNormal(Distribution):
    """``N(loc, Σ)`` with ``Σ`` given as ``covariance_matrix`` or its Cholesky factor ``scale_tril``."""

    has_rsample = True

    def __init__(self, loc: Any, covariance_matrix: Any = None, scale_tril: Any = None,
                 validate_args: bool = True) -> None:
        if (covariance_matrix is None) == (scale_tril is None):
            raise ValueError("pass exactly one of covariance_matrix or scale_tril")
        self.loc = _t(loc)
        if covariance_matrix is not None:
            cov = _t(covariance_matrix)
            if validate_args:
                c = cov.numpy()
                if not np.allclose(c, np.swapaxes(c, -1, -2), atol=1e-6):
                    raise ValueError("covariance_matrix must be symmetric")
                try:
                    np.linalg.cholesky(c)
                except np.linalg.LinAlgError:
                    raise ValueError("covariance_matrix must be positive definite") from None
            self.scale_tril = _cholesky(cov)
        else:
            self.scale_tril = _t(scale_tril)
        d = self.loc.shape[-1]
        if self.scale_tril.shape[-2:] != (d, d):
            raise ValueError(f"scale matrix must be {d}x{d}")
        batch = np.broadcast_shapes(self.loc.shape[:-1], self.scale_tril.shape[:-2])
        super().__init__(batch, (d,), validate_args)

    @property
    def covariance_matrix(self) -> Tensor:
        return self.scale_tril @ self.scale_tril.swapaxes(-1, -2)

    def rsample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        eps = _random.normal(key, self._extended(sample_shape), dtype=self.loc.dtype)
        return self.loc + (self.scale_tril @ eps[..., None])[..., 0]

    def _half_log_det(self) -> Tensor:
        return _diag(self.scale_tril).log().sum(axis=-1)

    def log_prob(self, value: Any) -> Tensor:
        diff = _t(value) - self.loc
        shape = np.broadcast_shapes(diff.shape[:-1], self.batch_shape)
        L = self.scale_tril
        if L.shape[:-2] != shape:
            L = _ops.broadcast_to(L, shape + L.shape[-2:])
        if diff.shape[:-1] != shape:
            diff = _ops.broadcast_to(diff, shape + diff.shape[-1:])
        z = _solve_lower(L, diff)
        d = self.event_shape[0]
        return -0.5 * (z * z).sum(axis=-1) - self._half_log_det() - 0.5 * d * _LOG_2PI

    def entropy(self) -> Tensor:
        d = self.event_shape[0]
        return 0.5 * d * (1 + _LOG_2PI) + self._half_log_det()

    @property
    def mean(self) -> Tensor:
        return self.loc

    @property
    def variance(self) -> Tensor:
        return _diag(self.covariance_matrix)


def _diag(m: Tensor) -> Tensor:
    d = m.shape[-1]
    eye = _ops.eye(d, dtype=m.dtype)
    return (m * eye).sum(axis=-1)


def _cholesky(cov: Tensor) -> Tensor:
    from .. import linalg

    return linalg.cholesky(cov)


def _solve_lower(L: Tensor, b: Tensor) -> Tensor:
    """``L^{-1} b`` for lower-triangular ``L`` and vectors ``b`` (differentiable)."""
    from .. import linalg

    return linalg.solve(L, b[..., None])[..., 0]


class Independent(Distribution):
    """Treat the last ``reinterpreted_batch_ndims`` batch dimensions of ``base`` as event dimensions."""

    def __init__(self, base: Distribution, reinterpreted_batch_ndims: int = 1) -> None:
        n = int(reinterpreted_batch_ndims)
        if n > len(base.batch_shape):
            raise ValueError("reinterpreted_batch_ndims exceeds the base batch rank")
        self.base, self.n = base, n
        split = len(base.batch_shape) - n
        super().__init__(base.batch_shape[:split], base.batch_shape[split:] + base.event_shape, base.validate_args)
        self.has_rsample = base.has_rsample

    def _sum(self, t: Tensor) -> Tensor:
        return t.sum(axis=tuple(range(-self.n, 0))) if self.n else t

    def rsample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        return self.base.rsample(sample_shape, key)

    def sample(self, sample_shape: Any = (), key: Any = None) -> Tensor:
        return self.base.sample(sample_shape, key)

    def log_prob(self, value: Any) -> Tensor:
        return self._sum(self.base.log_prob(value))

    def entropy(self) -> Tensor:
        return self._sum(self.base.entropy())

    @property
    def mean(self) -> Tensor:
        return self.base.mean

    @property
    def variance(self) -> Tensor:
        return self.base.variance


# --------------------------------------------------------------------------- #
# KL divergence
# --------------------------------------------------------------------------- #
_KL: dict[tuple[type, type], Callable[[Any, Any], Tensor]] = {}


def register_kl(p_type: type, q_type: type) -> Callable:
    """Decorator registering ``KL(p || q)`` for a pair of distribution classes."""

    def deco(fn: Callable) -> Callable:
        _KL[(p_type, q_type)] = fn
        return fn

    return deco


def kl_divergence(p: Distribution, q: Distribution) -> Tensor:
    """``KL(p || q)``, analytic for the registered pairs (differentiable)."""
    for (tp, tq), fn in _KL.items():
        if isinstance(p, tp) and isinstance(q, tq):
            return fn(p, q)
    raise NotImplementedError(f"no KL divergence registered for {type(p).__name__} || {type(q).__name__}")


@register_kl(Normal, Normal)
def _kl_normal(p: Normal, q: Normal) -> Tensor:
    vr = (p.scale / q.scale) ** 2
    t = ((p.loc - q.loc) / q.scale) ** 2
    return 0.5 * (vr + t - 1 - vr.log())


@register_kl(Bernoulli, Bernoulli)
def _kl_bernoulli(p: Bernoulli, q: Bernoulli) -> Tensor:
    return p.probs * (F.softplus(-q.logits) - F.softplus(-p.logits)) + \
        (1 - p.probs) * (F.softplus(q.logits) - F.softplus(p.logits))


@register_kl(Categorical, Categorical)
def _kl_categorical(p: Categorical, q: Categorical) -> Tensor:
    return (p.probs * _ops.where(p.probs > 0, p.logits - q.logits, 0.0)).sum(axis=-1)


@register_kl(Uniform, Uniform)
def _kl_uniform(p: Uniform, q: Uniform) -> Tensor:
    inside = _ops.logical_and(q.low <= p.low, p.high <= q.high)
    return _ops.where(inside, ((q.high - q.low) / (p.high - p.low)).log(), float("inf"))


@register_kl(Exponential, Exponential)
def _kl_exponential(p: Exponential, q: Exponential) -> Tensor:
    r = q.rate / p.rate
    return r - r.log() - 1


@register_kl(Laplace, Laplace)
def _kl_laplace(p: Laplace, q: Laplace) -> Tensor:
    sr = p.scale / q.scale
    d = (p.loc - q.loc).abs()
    return -sr.log() + d / q.scale + sr * (-d / p.scale).exp() - 1


@register_kl(MultivariateNormal, MultivariateNormal)
def _kl_mvn(p: MultivariateNormal, q: MultivariateNormal) -> Tensor:
    from .. import linalg

    d = p.event_shape[0]
    shape = np.broadcast_shapes(p.batch_shape, q.batch_shape)
    lq = q.scale_tril if q.scale_tril.shape[:-2] == shape else _ops.broadcast_to(q.scale_tril, shape + (d, d))
    lp = p.scale_tril if p.scale_tril.shape[:-2] == shape else _ops.broadcast_to(p.scale_tril, shape + (d, d))
    m = linalg.solve(lq, lp)  # Lq^{-1} Lp
    trace = (m * m).sum(axis=(-2, -1))
    diff = q.loc - p.loc
    diff = diff if diff.shape[:-1] == shape else _ops.broadcast_to(diff, shape + (d,))
    z = _solve_lower(lq, diff)
    return 0.5 * (trace + (z * z).sum(axis=-1) - d) + q._half_log_det() - p._half_log_det()


@register_kl(Independent, Independent)
def _kl_independent(p: Independent, q: Independent) -> Tensor:
    if p.n != q.n:
        raise NotImplementedError("Independent KL needs the same reinterpreted_batch_ndims")
    return p._sum(kl_divergence(p.base, q.base))
