"""Mixed-precision training: float16 compute, float32 master weights, dynamic loss scaling.

:class:`MixedPrecisionOptimizer` keeps the model's floating-point parameters in
``float16`` (halving activation and weight memory) while the optimizer updates
``float32`` master copies, so small updates are not lost to fp16 rounding.
Gradients are computed on a scaled loss to avoid fp16 underflow;
:class:`GradScaler` adjusts the scale dynamically (skip the step and halve the
scale on overflow, double it after ``growth_interval`` clean steps), with the
same semantics as ``torch.cuda.amp.GradScaler``.

On CPUs NumPy runs float16 arithmetic in software, so expect *memory* savings
but slower steps than float32; on GPUs (CuPy backend) fp16 runs natively.
``bfloat16`` compute needs hardware support that NumPy does not expose and is
not available on the NumPy backend.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

import numpy as np

from ._tensor import Parameter, Tensor, _make

__all__ = ["GradScaler", "MixedPrecisionOptimizer", "cast_model"]


class GradScaler:
    """Dynamic loss scaling (see module docstring)."""

    def __init__(self, init_scale: float = 2.0 ** 16, growth_factor: float = 2.0, backoff_factor: float = 0.5,
                 growth_interval: int = 2000, enabled: bool = True) -> None:
        if growth_factor <= 1.0 or not 0.0 < backoff_factor < 1.0:
            raise ValueError("need growth_factor > 1 and 0 < backoff_factor < 1")
        self.scale_value = float(init_scale)
        self.growth_factor, self.backoff_factor = float(growth_factor), float(backoff_factor)
        self.growth_interval, self.enabled = int(growth_interval), bool(enabled)
        self._growth_tracker = 0
        self.found_inf = False
        self._unscaled = False

    def get_scale(self) -> float:
        return self.scale_value if self.enabled else 1.0

    def scale(self, loss: Tensor) -> Tensor:
        return loss * self.get_scale() if self.enabled else loss

    def unscale_(self, params: Iterable[Tensor]) -> bool:
        """Divide gradients by the scale in place; returns True if any is inf/NaN."""
        inv = 1.0 / self.get_scale()
        found = False
        for p in params:
            if p.grad is None:
                continue
            g = p.grad.data
            if not np.all(np.isfinite(g)):
                found = True
            g *= inv
        self.found_inf, self._unscaled = found, True
        return found

    def step(self, optimizer: Any, params: Optional[Iterable[Tensor]] = None) -> bool:
        """Unscale (if not done), then step unless gradients overflowed. Returns True if stepped."""
        if not self._unscaled:
            params = params if params is not None else [p for g in optimizer.param_groups for p in g["params"]]
            self.unscale_(params)
        if self.found_inf:
            return False
        optimizer.step()
        return True

    def update(self) -> None:
        if self.enabled:
            if self.found_inf:
                self.scale_value *= self.backoff_factor
                self._growth_tracker = 0
            else:
                self._growth_tracker += 1
                if self._growth_tracker == self.growth_interval:
                    self.scale_value *= self.growth_factor
                    self._growth_tracker = 0
        self.found_inf, self._unscaled = False, False

    def state_dict(self) -> dict:
        return {"scale": self.scale_value, "growth_tracker": self._growth_tracker}

    def load_state_dict(self, state: dict) -> None:
        self.scale_value, self._growth_tracker = float(state["scale"]), int(state["growth_tracker"])


def cast_model(model: Any, dtype: Any = np.float16) -> Any:
    """Cast every floating-point parameter and buffer of ``model`` to ``dtype`` (in place)."""
    dtype = np.dtype(dtype)
    for p in model.parameters():
        if p.dtype.kind == "f":
            p.data = p.data.astype(dtype)
    for b in model.buffers():
        if b.dtype.kind == "f":
            b.data = b.data.astype(dtype)
    return model


class MixedPrecisionOptimizer:
    """Train ``model`` in ``float16`` with ``float32`` master weights and loss scaling.

    Example::

        mp = ax.amp.MixedPrecisionOptimizer(model, ax.optim.AdamW, lr=1e-3)
        for x, y in loader:
            loss = loss_fn(model(mp.cast(x)).astype("float32"), y)
            mp.zero_grad()
            mp.backward(loss)
            mp.step()          # returns False when the step was skipped (overflow)
    """

    def __init__(self, model: Any, optimizer_cls: Callable[..., Any], dtype: Any = np.float16,
                 scaler: Optional[GradScaler] = None, **optimizer_kwargs: Any) -> None:
        self.model = model
        self.dtype = np.dtype(dtype)
        if self.dtype.kind != "f" or self.dtype.itemsize >= 4:
            raise ValueError(f"dtype must be a 16-bit float type, got {self.dtype}")
        self.params = [p for p in model.parameters() if p.requires_grad and p.dtype.kind == "f"]
        if not self.params:
            raise ValueError("model has no trainable floating-point parameters")
        self.master = [Parameter(p.data.astype(np.float32)) for p in self.params]
        cast_model(model, self.dtype)
        self.optimizer = optimizer_cls(self.master, **optimizer_kwargs)
        self.scaler = scaler if scaler is not None else GradScaler()
        self.skipped_steps = 0

    def cast(self, x: Any) -> Tensor:
        """Cast a floating-point input to the compute dtype."""
        t = x if isinstance(x, Tensor) else _make(np.asarray(x))
        return t.astype(self.dtype) if t.dtype.kind == "f" else t

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None
        for m in self.master:
            m.grad = None

    def backward(self, loss: Tensor) -> None:
        if loss.dtype != np.float32:
            loss = loss.astype(np.float32)
        self.scaler.scale(loss).backward()

    def step(self) -> bool:
        for p, m in zip(self.params, self.master):
            m.grad = None if p.grad is None else _make(p.grad.data.astype(np.float32))
        stepped = self.scaler.step(self.optimizer, self.master)
        if stepped:
            for p, m in zip(self.params, self.master):
                p.data = m.data.astype(self.dtype)
        else:
            self.skipped_steps += 1
        self.scaler.update()
        return stepped

    @property
    def param_groups(self) -> list:
        return self.optimizer.param_groups

    def state_dict(self) -> dict:
        return {"optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
                "master": [m.numpy() for m in self.master]}

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        for p, m, arr in zip(self.params, self.master, state["master"]):
            m.data = np.asarray(arr, dtype=np.float32)
            p.data = m.data.astype(self.dtype)
