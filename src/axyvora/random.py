"""Random number generation.

Two styles are supported:

* **Stateful** (PyTorch / NumPy style): ``ax.manual_seed(0)`` then ``ax.randn(3)``.
* **Functional keys** (JAX style): explicit, splittable PRNG keys make random
  code reproducible and safe to use inside :func:`axyvora.jit`::

      key = ax.random.key(0)
      key, sub = ax.random.split(key)
      w = ax.random.normal(sub, (3, 4))

Keys are ``uint32`` tensors of shape ``(2,)``.  Splitting uses NumPy's
``SeedSequence``; streams therefore differ from JAX's threefry generator.
"""

from __future__ import annotations

import random as _pyrandom
from typing import Any, Optional, Sequence

import numpy as np

from . import dtypes as _dt
from . import ops as _ops
from ._state import RNG
from ._tensor import Function, Tensor, _make
from .ops import creation as _C
from .ops._helpers import to_tensor

__all__ = [
    "manual_seed", "seed", "seed_everything", "get_rng_state", "set_rng_state", "key", "PRNGKey",
    "split", "fold_in", "uniform", "normal", "randint", "bernoulli", "permutation", "categorical",
    "gumbel", "choice", "truncated_normal",
]


def manual_seed(seed: int) -> None:
    """Seed the global generator used by ``ax.randn``, initialisers, dropout, ..."""
    RNG.manual_seed(seed)


seed = manual_seed


def seed_everything(seed: int) -> None:
    """Seed Axyvora, NumPy's legacy global RNG and Python's ``random`` module."""
    manual_seed(seed)
    np.random.seed(seed % (2 ** 32))  # noqa: NPY002 - intentionally seeds NumPy's legacy global RNG
    _pyrandom.seed(seed)


def get_rng_state() -> dict:
    return RNG.generator.bit_generator.state


def set_rng_state(state: dict) -> None:
    RNG.generator.bit_generator.state = state


# --------------------------------------------------------------------------- #
# explicit keys
# --------------------------------------------------------------------------- #
def key(seed: int) -> Tensor:
    """Create a PRNG key from an integer seed."""
    s = int(seed) % (2 ** 64)
    return _make(np.array([s >> 32, s & 0xFFFFFFFF], dtype=np.uint32))


PRNGKey = key


class RandomSplit(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, k, num):
        ss = np.random.SeedSequence([int(v) for v in np.asarray(k).astype(np.uint64).ravel()])
        return ss.generate_state(2 * num, dtype=np.uint32).reshape(num, 2)


class RandomFoldIn(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, k, data):
        ints = [int(v) for v in np.asarray(k).astype(np.uint64).ravel()] + [int(data) % (2 ** 32), 0x9E3779B9]
        return np.random.SeedSequence(ints).generate_state(2, dtype=np.uint32)


def split(k: Any, num: int = 2) -> Tensor:
    """Split a key into ``num`` new independent keys (shape ``(num, 2)``)."""
    return RandomSplit.apply(to_tensor(k), num=int(num))


def fold_in(k: Any, data: int) -> Tensor:
    """Derive a new key from ``k`` and an integer (e.g. a step or device index)."""
    return RandomFoldIn.apply(to_tensor(k), data=int(data))


def _shape(shape: Any) -> tuple:
    if shape is None:
        return ()
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def _keys(k: Any) -> tuple:
    return () if k is None else (to_tensor(k),)


def uniform(k: Any = None, shape: Any = (), dtype: Any = None, minval: float = 0.0,
            maxval: float = 1.0) -> Tensor:
    dt = _dt.get_default_dtype() if dtype is None else _dt.to_dtype(dtype)
    return _C.RandomUniform.apply(*_keys(k), shape=_shape(shape), low=float(minval), high=float(maxval), dtype=dt)


def normal(k: Any = None, shape: Any = (), dtype: Any = None, mean: float = 0.0, std: float = 1.0) -> Tensor:
    dt = _dt.get_default_dtype() if dtype is None else _dt.to_dtype(dtype)
    return _C.RandomNormal.apply(*_keys(k), shape=_shape(shape), mean=float(mean), std=float(std), dtype=dt)


def randint(k: Any = None, shape: Any = (), minval: int = 0, maxval: int = 2, dtype: Any = np.int64) -> Tensor:
    return _C.RandomInt.apply(*_keys(k), shape=_shape(shape), low=int(minval), high=int(maxval),
                              dtype=_dt.to_dtype(dtype))


def bernoulli(k: Any = None, p: float = 0.5, shape: Any = ()) -> Tensor:
    """Boolean samples with ``P(True) = p``."""
    return uniform(k, shape) < p


def permutation(k: Any, x: Any) -> Tensor:
    """Random permutation of ``range(x)`` (int) or of the first axis of tensor ``x``."""
    if isinstance(x, (int, np.integer)):
        return _C.RandomPermutation.apply(*_keys(k), n=int(x))
    x = to_tensor(x)
    perm = _C.RandomPermutation.apply(*_keys(k), n=x.shape[0])
    return x[perm]


def gumbel(k: Any = None, shape: Any = (), dtype: Any = None) -> Tensor:
    u = uniform(k, shape, dtype, minval=1e-7, maxval=1.0)
    return -_ops.log(-_ops.log(u))


def categorical(k: Any, logits: Any, axis: int = -1) -> Tensor:
    """Sample class indices from unnormalised ``logits`` (Gumbel-max trick)."""
    logits = to_tensor(logits)
    return _ops.argmax(logits + gumbel(k, logits.shape, logits.dtype), axis=axis)


def choice(k: Any, a: Any, shape: Sequence[int] = (), replace: bool = True, p: Optional[Any] = None) -> Tensor:
    """Eager sampling from ``a`` (an int ``n`` or a 1-D tensor)."""
    rng = _C.rng_from_key(to_tensor(k).data) if k is not None else RNG.generator
    pool = np.arange(a) if isinstance(a, (int, np.integer)) else to_tensor(a).numpy()
    probs = None if p is None else to_tensor(p).numpy()
    return _make(rng.choice(pool, size=_shape(shape), replace=replace, p=probs))


def truncated_normal(k: Any = None, lower: float = -2.0, upper: float = 2.0, shape: Any = (),
                     dtype: Any = None) -> Tensor:
    """Eager standard-normal samples truncated to ``[lower, upper]`` (rejection sampling)."""
    rng = _C.rng_from_key(to_tensor(k).data) if k is not None else RNG.generator
    size = int(np.prod(_shape(shape))) if _shape(shape) else 1
    out = np.empty(0)
    while out.size < size:
        draw = rng.standard_normal(max(2 * size, 16))
        out = np.concatenate([out, draw[(draw >= lower) & (draw <= upper)]])
    dt = _dt.get_default_dtype() if dtype is None else _dt.to_dtype(dtype)
    return _make(out[:size].reshape(_shape(shape)).astype(dt))
