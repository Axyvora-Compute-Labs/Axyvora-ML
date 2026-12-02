"""Weight averaging: exponential moving averages (EMA) and stochastic weight averaging (SWA).

PyTorch-compatible API (``torch.optim.swa_utils``)::

    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999))
    swa = AveragedModel(model)                      # equal-weight running mean (SWA)
    for batch in loader:
        ...; optimizer.step()
        ema.update_parameters(model)
    update_bn(loader, swa)                          # recompute BatchNorm statistics for the averaged weights
    ema(x)                                          # an AveragedModel is a Module: evaluate / export it

``SWALR`` anneals the learning rate to a constant SWA value. For the ``Trainer`` there is
the :class:`axyvora.train.WeightAveraging` callback.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Iterable, Optional

import numpy as np

from .._state import no_grad
from .._tensor import Tensor
from ..nn.modules.module import Module
from .lr_scheduler import LRScheduler
from .optimizer import Optimizer

__all__ = ["AveragedModel", "get_ema_avg_fn", "get_ema_multi_avg_fn", "get_swa_avg_fn", "get_swa_multi_avg_fn",
           "update_bn", "SWALR"]

AvgFn = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def get_ema_avg_fn(decay: float = 0.999) -> AvgFn:
    """``avg = decay * avg + (1 - decay) * new`` for one array."""
    if not 0.0 <= decay <= 1.0:
        raise ValueError(f"decay must be in [0, 1], got {decay}")

    def ema(avg: np.ndarray, new: np.ndarray, num_averaged: int) -> np.ndarray:
        return decay * avg + (1.0 - decay) * new

    return ema


def get_swa_avg_fn() -> AvgFn:
    """Equal-weight running mean: ``avg + (new - avg) / (n + 1)``."""

    def swa(avg: np.ndarray, new: np.ndarray, num_averaged: int) -> np.ndarray:
        return avg + (new - avg) / (num_averaged + 1)

    return swa


def get_ema_multi_avg_fn(decay: float = 0.999) -> Callable[[list, list, int], None]:
    """In-place EMA over lists of arrays (the fast path used by :class:`AveragedModel`)."""
    if not 0.0 <= decay <= 1.0:
        raise ValueError(f"decay must be in [0, 1], got {decay}")

    def ema(avgs: list, news: list, num_averaged: int) -> None:
        for a, n in zip(avgs, news):
            a *= decay
            a += (1.0 - decay) * n

    return ema


def get_swa_multi_avg_fn() -> Callable[[list, list, int], None]:
    def swa(avgs: list, news: list, num_averaged: int) -> None:
        for a, n in zip(avgs, news):
            a += (n - a) / (num_averaged + 1)

    return swa


class AveragedModel(Module):
    """A copy of ``model`` whose parameters are a running average of ``model``'s.

    Args:
        model: the module being trained (it is deep-copied; the copy is ``self.module``).
        avg_fn: ``(avg, new, num_averaged) -> new_avg`` per array.
        multi_avg_fn: in-place ``(avgs, news, num_averaged)`` over all arrays (takes precedence).
            Default: SWA (equal-weight mean).
        use_buffers: also average floating-point buffers (e.g. BatchNorm running statistics).
            Otherwise floating buffers keep their first copy (recompute them with
            :func:`update_bn`) and integer buffers are copied from ``model`` on each update.

    The first call to :meth:`update_parameters` copies the weights; later calls average.
    """

    def __init__(self, model: Module, avg_fn: Optional[AvgFn] = None, multi_avg_fn: Optional[Callable] = None,
                 use_buffers: bool = False) -> None:
        super().__init__()
        self.module = copy.deepcopy(model)
        self.register_buffer("n_averaged", Tensor(np.array(0, dtype=np.int64)))
        self.avg_fn, self.multi_avg_fn, self.use_buffers = avg_fn, multi_avg_fn, use_buffers

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)

    def _pairs(self, model: Module) -> tuple[list, list]:
        mine = list(self.module.parameters())
        theirs = list(model.parameters())
        if self.use_buffers:
            mine += [b for b in self.module.buffers() if b is not None and b.data.dtype.kind == "f"]
            theirs += [b for b in model.buffers() if b is not None and b.data.dtype.kind == "f"]
        if len(mine) != len(theirs):
            raise ValueError("the model's parameters do not match the averaged model's")
        return mine, theirs

    def update_parameters(self, model: Module) -> None:
        """Fold ``model``'s current weights into the average."""
        mine, theirs = self._pairs(model)
        n = int(self.n_averaged.data)
        with no_grad():
            if n == 0:
                for a, b in zip(mine, theirs):
                    a.data[...] = b.data
            elif self.avg_fn is not None and self.multi_avg_fn is None:
                for a, b in zip(mine, theirs):
                    a.data[...] = self.avg_fn(a.data, b.data.astype(a.data.dtype, copy=False), n)
            else:
                fn = self.multi_avg_fn or get_swa_multi_avg_fn()
                fn([a.data for a in mine], [b.data.astype(a.data.dtype, copy=False) for a, b in zip(mine, theirs)], n)
            if not self.use_buffers:  # keep integer buffers (e.g. num_batches_tracked) in sync
                for a, b in zip(self.module.buffers(), model.buffers()):
                    if a is not None and b is not None and a.data.dtype.kind != "f":
                        a.data[...] = b.data
        self.n_averaged.data[...] = n + 1

    def copy_to(self, model: Module) -> None:
        """Write the averaged weights (and buffers) into ``model``, e.g. at the end of training."""
        model.load_state_dict(self.module.state_dict())


def update_bn(loader: Iterable, model: Module, device: Any = None) -> None:
    """Recompute BatchNorm running statistics with one pass over ``loader``.

    Averaged weights need statistics of their own: the running means and variances
    collected during training belong to the individual weights. Batches may be arrays,
    tensors or ``(inputs, target)`` tuples (the first element is used).
    """
    bns = [m for m in model.modules() if hasattr(m, "reset_running_stats") and hasattr(m, "momentum")]
    if not bns:
        return
    saved = [(m, m.momentum) for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over the pass
    was_training = model.training
    model.train()
    try:
        with no_grad():
            for batch in loader:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                x = x if isinstance(x, Tensor) else Tensor(np.asarray(x))
                if device is not None:
                    x = x.to(device)
                model(x)
    finally:
        for m, mom in saved:
            m.momentum = mom
        model.train(was_training)


class SWALR(LRScheduler):
    """Anneal each group's learning rate to ``swa_lr`` over ``anneal_epochs``, then hold it.

    ``anneal_strategy``: ``"cos"`` or ``"linear"``.
    """

    def __init__(self, optimizer: Optimizer, swa_lr: Any, anneal_epochs: int = 10, anneal_strategy: str = "cos",
                 last_epoch: int = -1) -> None:
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError("anneal_strategy must be 'cos' or 'linear'")
        n = len(optimizer.param_groups)
        self.swa_lrs = list(swa_lr) if isinstance(swa_lr, (list, tuple)) else [float(swa_lr)] * n
        if len(self.swa_lrs) != n:
            raise ValueError("swa_lr must be a float or one value per parameter group")
        self.anneal_epochs, self.anneal_strategy = max(0, int(anneal_epochs)), anneal_strategy
        self.start_lrs = [g["lr"] for g in optimizer.param_groups]
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        t = 1.0 if self.anneal_epochs == 0 else min(1.0, max(0, self.last_epoch) / self.anneal_epochs)
        alpha = (1 - math.cos(math.pi * t)) / 2 if self.anneal_strategy == "cos" else t
        return [s * alpha + lr0 * (1 - alpha) for s, lr0 in zip(self.swa_lrs, self.start_lrs)]
