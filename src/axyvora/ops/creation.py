"""Tensor-creation and random primitives.

They are ordinary (input-less) ops so the JIT tracer records them; random ops
draw fresh numbers on every replay of a compiled graph.  Random ops take an
optional explicit PRNG key tensor (JAX style) as their first input; without a
key they use the global generator seeded by :func:`axyvora.manual_seed`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import backend as _backend
from .. import dtypes as _dt
from .._state import RNG
from .._tensor import Function, Tensor
from ._helpers import xp_of


def _xp(device: Any) -> Any:
    return _backend.get_array_module(device)


def rng_from_key(key: Any) -> np.random.Generator:
    k = np.asarray(_backend.to_device(key, "cpu")).astype(np.uint64).ravel()
    return np.random.default_rng([int(v) for v in k])


def _rng(keys: tuple) -> np.random.Generator:
    return rng_from_key(keys[0]) if keys else RNG.generator


def _place(arr: np.ndarray, device: Any) -> Any:
    if device is None or _backend.Device(device).type == "cpu":
        return arr
    return _backend.to_device(arr, device)  # pragma: no cover - GPU only


class Full(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, shape, fill_value, dtype, device=None):
        return _xp(device).full(shape, fill_value, dtype=dtype)


class FullLike(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x, fill_value, dtype=None):
        return xp_of(x).full_like(x, fill_value, dtype=dtype)


class Arange(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, start, stop, step, dtype, device=None):
        return _xp(device).arange(start, stop, step, dtype=dtype)


class Linspace(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, start, stop, num, dtype, device=None):
        return _xp(device).linspace(start, stop, num, dtype=dtype)


class Eye(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, n, m, k, dtype, device=None):
        return _xp(device).eye(n, m, k, dtype=dtype)


class RandomUniform(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, *key, shape, low, high, dtype, device=None):
        return _place(_rng(key).uniform(low, high, size=shape).astype(dtype), device)


class RandomNormal(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, *key, shape, mean, std, dtype, device=None):
        return _place(_rng(key).normal(mean, std, size=shape).astype(dtype), device)


class RandomNormalLike(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x, *key, mean, std):
        vals = _rng(key).normal(mean, std, size=x.shape).astype(x.dtype)
        return _place(vals, _backend.device_of(x))


class RandomInt(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, *key, shape, low, high, dtype, device=None):
        return _place(_rng(key).integers(low, high, size=shape).astype(dtype), device)


class RandomBernoulliLike(Function):
    """Mask with ``P(1) = p`` and the shape/dtype of ``x`` (used by dropout)."""

    differentiable = False

    @staticmethod
    def forward(ctx, x, *key, p):
        mask = (_rng(key).random(size=x.shape) < p).astype(x.dtype)
        return _place(mask, _backend.device_of(x))


class RandomDropoutMask(Function):
    """Inverted-dropout mask shaped like ``x``: ``1 / (1 - p)`` with probability ``1 - p``, else 0.

    One op instead of a 0/1 mask and a separate rescale, drawn with fewer random bits than
    :func:`bernoulli_like` (which keeps float64 draws for arbitrary probabilities). For rates in
    [0.01, 0.99], 16-bit integers against a rounded threshold: the keep probability is within 2**-17
    of ``1 - p`` (under 0.1% of the rate) and the mask is built about 1.8x faster than from float32
    uniforms. Rarer or more certain drops use float32 uniforms (resolution 2**-24).
    """

    differentiable = False

    @staticmethod
    def forward(ctx, x, *key, p):
        keep = 1.0 - p
        rng = _rng(key)
        if 0.01 <= p <= 0.99:
            bits = rng.integers(0, 1 << 16, size=x.shape, dtype=np.uint16)
            mask = (bits < np.uint16(round(keep * (1 << 16)))).astype(x.dtype)
        else:
            mask = (rng.random(size=x.shape, dtype=np.float32) < keep).astype(x.dtype)
        mask *= mask.dtype.type(1.0 / keep)
        return _place(mask, _backend.device_of(x))


class RandomPermutation(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, *key, n, device=None):
        return _place(_rng(key).permutation(n).astype(np.int64), device)


# --------------------------------------------------------------------------- #
# functional helpers used by other ops
# --------------------------------------------------------------------------- #
def full_like(x: Tensor, fill_value: Any, dtype: Any = None) -> Tensor:
    return FullLike.apply(x, fill_value=fill_value, dtype=None if dtype is None else _dt.to_dtype(dtype))
