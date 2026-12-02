"""Pure, composable gradient transformations (Optax style) over pytrees.

Everything is written with tensor ops, so a whole training step can be
compiled with :func:`axyvora.jit`::

    opt = axo.chain(axo.clip_by_global_norm(1.0), axo.adamw(1e-3))
    state = opt.init(params)

    @ax.jit
    def train_step(params, state, x, y):
        loss, grads = ax.value_and_grad(loss_fn)(params, x, y)
        updates, state = opt.update(grads, state, params)
        return axo.apply_updates(params, updates), state, loss
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional, Union

import numpy as np

from .. import ops as _ops
from .._tensor import Tensor, _make
from ..tree import tree_leaves, tree_map

__all__ = [
    "GradientTransformation", "chain", "sgd", "adam", "adamw", "rmsprop", "lion", "clip_by_global_norm",
    "add_decayed_weights", "scale", "scale_by_schedule", "apply_updates", "global_norm",
    "constant_schedule", "cosine_decay_schedule", "warmup_cosine_decay_schedule", "exponential_decay",
]

Schedule = Union[float, Callable[[Tensor], Any]]


class GradientTransformation(NamedTuple):
    init: Callable[[Any], Any]
    update: Callable[..., tuple[Any, Any]]


def _zeros_like_tree(tree: Any) -> Any:
    return tree_map(lambda p: _ops.zeros_like(p), tree)


def _count() -> Tensor:
    return _make(np.zeros((), dtype=np.int64))


def _lr(lr: Schedule, count: Tensor) -> Any:
    return lr(count) if callable(lr) else lr


def apply_updates(params: Any, updates: Any) -> Any:
    """``params + updates`` leaf-wise."""
    return tree_map(lambda p, u: p + u.astype(p.dtype), params, updates)


def global_norm(tree: Any) -> Tensor:
    leaves = tree_leaves(tree)
    return _ops.sqrt(sum((leaf * leaf).sum() for leaf in leaves))


def chain(*transforms: GradientTransformation) -> GradientTransformation:
    def init(params: Any) -> tuple:
        return tuple(t.init(params) for t in transforms)

    def update(updates: Any, state: tuple, params: Any = None) -> tuple[Any, tuple]:
        new_state = []
        for t, s in zip(transforms, state):
            updates, s = t.update(updates, s, params)
            new_state.append(s)
        return updates, tuple(new_state)

    return GradientTransformation(init, update)


def scale(step_size: float) -> GradientTransformation:
    return GradientTransformation(lambda p: (), lambda u, s, p=None: (tree_map(lambda x: x * step_size, u), s))


def scale_by_schedule(schedule: Callable[[Tensor], Any]) -> GradientTransformation:
    def update(u: Any, state: Tensor, params: Any = None) -> tuple:
        f = schedule(state)
        return tree_map(lambda x: x * f, u), state + 1

    return GradientTransformation(lambda p: _count(), update)


def clip_by_global_norm(max_norm: float) -> GradientTransformation:
    def update(u: Any, s: Any, params: Any = None) -> tuple:
        norm = global_norm(u)
        factor = _ops.minimum(max_norm / (norm + 1e-6), 1.0)
        return tree_map(lambda x: x * factor.astype(x.dtype), u), s

    return GradientTransformation(lambda p: (), update)


def add_decayed_weights(weight_decay: float) -> GradientTransformation:
    def update(u: Any, s: Any, params: Any = None) -> tuple:
        if params is None:
            raise ValueError("add_decayed_weights needs params")
        return tree_map(lambda g, p: g + weight_decay * p, u, params), s

    return GradientTransformation(lambda p: (), update)


def sgd(learning_rate: Schedule, momentum: float = 0.0, nesterov: bool = False) -> GradientTransformation:
    def init(params: Any) -> dict:
        return {"count": _count(), "trace": _zeros_like_tree(params) if momentum else None}

    def update(grads: Any, state: dict, params: Any = None) -> tuple:
        lr = _lr(learning_rate, state["count"])
        trace = state["trace"]
        if momentum:
            trace = tree_map(lambda t, g: t * momentum + g, trace, grads)
            direction = tree_map(lambda t, g: g + momentum * t, trace, grads) if nesterov else trace
        else:
            direction = grads
        updates = tree_map(lambda d: -lr * d, direction)
        return updates, {"count": state["count"] + 1, "trace": trace}

    return GradientTransformation(init, update)


def adam(learning_rate: Schedule, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8,
         weight_decay: float = 0.0) -> GradientTransformation:
    """Adam; with ``weight_decay > 0`` this is AdamW (decoupled decay)."""

    def init(params: Any) -> dict:
        return {"count": _count(), "mu": _zeros_like_tree(params), "nu": _zeros_like_tree(params)}

    def update(grads: Any, state: dict, params: Any = None) -> tuple:
        count = state["count"] + 1
        mu = tree_map(lambda m, g: m * b1 + g * (1 - b1), state["mu"], grads)
        nu = tree_map(lambda v, g: v * b2 + g * g * (1 - b2), state["nu"], grads)
        t = count.astype(np.float64)
        bc1 = 1.0 - _ops.pow(b1, t)
        bc2 = 1.0 - _ops.pow(b2, t)
        lr = _lr(learning_rate, state["count"])

        def leaf(m: Tensor, v: Tensor, p: Optional[Tensor]) -> Tensor:
            step = (m / bc1.astype(m.dtype)) / (_ops.sqrt(v / bc2.astype(v.dtype)) + eps)
            if weight_decay and p is not None:
                step = step + weight_decay * p
            return -lr * step

        if weight_decay:
            if params is None:
                raise ValueError("adamw needs params for weight decay")
            updates = tree_map(leaf, mu, nu, params)
        else:
            updates = tree_map(lambda m, v: leaf(m, v, None), mu, nu)
        return updates, {"count": count, "mu": mu, "nu": nu}

    return GradientTransformation(init, update)


def adamw(learning_rate: Schedule, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8,
          weight_decay: float = 1e-4) -> GradientTransformation:
    return adam(learning_rate, b1, b2, eps, weight_decay)


def rmsprop(learning_rate: Schedule, decay: float = 0.9, eps: float = 1e-8) -> GradientTransformation:
    def init(params: Any) -> dict:
        return {"count": _count(), "nu": _zeros_like_tree(params)}

    def update(grads: Any, state: dict, params: Any = None) -> tuple:
        nu = tree_map(lambda v, g: v * decay + g * g * (1 - decay), state["nu"], grads)
        lr = _lr(learning_rate, state["count"])
        updates = tree_map(lambda g, v: -lr * g / (_ops.sqrt(v) + eps), grads, nu)
        return updates, {"count": state["count"] + 1, "nu": nu}

    return GradientTransformation(init, update)


def lion(learning_rate: Schedule, b1: float = 0.9, b2: float = 0.99,
         weight_decay: float = 0.0) -> GradientTransformation:
    def init(params: Any) -> dict:
        return {"count": _count(), "mu": _zeros_like_tree(params)}

    def update(grads: Any, state: dict, params: Any = None) -> tuple:
        lr = _lr(learning_rate, state["count"])

        def leaf(m: Tensor, g: Tensor, p: Optional[Tensor]) -> Tensor:
            u = _ops.sign(m * b1 + g * (1 - b1))
            if weight_decay and p is not None:
                u = u + weight_decay * p
            return -lr * u

        updates = tree_map(leaf, state["mu"], grads, params) if weight_decay else \
            tree_map(lambda m, g: leaf(m, g, None), state["mu"], grads)
        mu = tree_map(lambda m, g: m * b2 + g * (1 - b2), state["mu"], grads)
        return updates, {"count": state["count"] + 1, "mu": mu}

    return GradientTransformation(init, update)


# --------------------------------------------------------------------------- #
# schedules (count -> multiplier/value), usable as ``learning_rate``
# --------------------------------------------------------------------------- #
def constant_schedule(value: float) -> Callable[[Tensor], float]:
    return lambda count: value


def exponential_decay(init_value: float, decay_rate: float, transition_steps: int) -> Callable[[Tensor], Tensor]:
    return lambda count: init_value * _ops.pow(decay_rate, count.astype(np.float64) / transition_steps)


def cosine_decay_schedule(init_value: float, decay_steps: int, alpha: float = 0.0) -> Callable[[Tensor], Tensor]:
    def sched(count: Tensor) -> Tensor:
        frac = _ops.minimum(count.astype(np.float64) / decay_steps, 1.0)
        cos = 0.5 * (1 + _ops.cos(frac * np.pi))
        return init_value * ((1 - alpha) * cos + alpha)

    return sched


def warmup_cosine_decay_schedule(init_value: float, peak_value: float, warmup_steps: int, decay_steps: int,
                                 end_value: float = 0.0) -> Callable[[Tensor], Tensor]:
    def sched(count: Tensor) -> Tensor:
        c = count.astype(np.float64)
        warm = init_value + (peak_value - init_value) * _ops.minimum(c / max(warmup_steps, 1), 1.0)
        frac = _ops.clip((c - warmup_steps) / max(decay_steps - warmup_steps, 1), 0.0, 1.0)
        cos = end_value + (peak_value - end_value) * 0.5 * (1 + _ops.cos(frac * np.pi))
        return _ops.where(c < warmup_steps, warm, cos)

    return sched
