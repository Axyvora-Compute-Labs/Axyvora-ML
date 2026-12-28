"""Model pruning and structured sparsity.

::

    from axyvora import prune

    masks = prune.magnitude(model, amount=0.8, scope="global")     # zero the 80 % smallest weights
    masks.apply()                                                    # re-apply after each optimizer step
    trainer = ax.Trainer(..., callbacks=[prune.GradualPruning(0.9, start_epoch=1, end_epoch=8)])
    prune.n_m_sparsity(model, n=2, m=4)                              # 2:4 semi-structured sparsity
    small = prune.prune_channels(model, amount=0.5, example_input=x) # physically remove neurons / channels
    prune.sparsity_report(model)

* **Unstructured** (:func:`magnitude`): masks the weights with the smallest magnitude, per layer
  or globally across layers. Shrinks a compressed (sparse) file, not dense compute.
* **N:M semi-structured** (:func:`n_m_sparsity`): keeps the ``n`` largest of every ``m``
  consecutive input weights — the pattern sparse tensor cores accelerate (2:4 on NVIDIA Ampere+).
  On CPU it saves no compute; it prepares a model for such hardware.
* **Structured** (:func:`prune_channels`): removes whole output neurons of ``Linear`` layers and
  output channels of ``Conv2d`` layers (lowest L1 norm) inside an ``nn.Sequential``, together with
  the matching inputs of the next layer (through BatchNorm, activations, pooling, dropout and
  ``Flatten``). The result is a smaller dense model: fewer FLOPs, measurably faster everywhere.
* **Gradual pruning** (:class:`GradualPruning`): the cubic schedule of Zhu & Gupta (2017), raising
  sparsity from 0 to the target during training so the network adapts.
"""

from __future__ import annotations

import warnings
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from ._state import no_grad
from ._tensor import Parameter, Tensor
from .nn.modules.layers import BatchNorm1d, BatchNorm2d, Conv2d, Flatten, Linear
from .nn.modules.module import Module, Sequential
from .train import Callback

__all__ = ["magnitude", "n_m_sparsity", "prune_channels", "PruningMasks", "GradualPruning", "sparsity_report",
           "prunable_parameters"]


def prunable_parameters(model: Module, types: Sequence[type] = (Linear, Conv2d)) -> list[tuple[str, Parameter]]:
    """``(name, weight)`` of every ``Linear`` / ``Conv2d`` weight in ``model``."""
    out = []
    for name, m in model.named_modules():
        if isinstance(m, tuple(types)) and getattr(m, "weight", None) is not None:
            out.append((f"{name}.weight" if name else "weight", m.weight))
    return out


class PruningMasks:
    """Binary masks for some parameters; :meth:`apply` zeroes the pruned weights (and their gradients)."""

    def __init__(self, masks: dict[str, tuple[Parameter, np.ndarray]]) -> None:
        self.masks = masks

    def apply(self) -> None:
        with no_grad():
            for p, m in self.masks.values():
                p.data[...] = p.data * m
                if p.grad is not None:
                    p.grad.data[...] = p.grad.data * m

    @property
    def sparsity(self) -> float:
        total = sum(m.size for _, m in self.masks.values())
        return 1.0 - sum(m.sum() for _, m in self.masks.values()) / max(total, 1)

    def __repr__(self) -> str:
        return f"PruningMasks({len(self.masks)} tensors, sparsity={self.sparsity:.3f})"


def magnitude(model: Module, amount: float, scope: str = "layer", params: Optional[Iterable] = None) -> PruningMasks:
    """Mask the ``amount`` fraction of weights with the smallest magnitude (``scope``: layer / global)."""
    if not 0.0 <= amount < 1.0:
        raise ValueError("amount must be in [0, 1)")
    targets = list(params) if params is not None else prunable_parameters(model)
    masks = {}
    if scope == "global":
        allw = np.concatenate([np.abs(p.data).ravel() for _, p in targets]) if targets else np.zeros(0)
        k = int(amount * allw.size)
        keep = np.ones(allw.size, dtype=bool)
        if k:
            keep[np.argpartition(allw, k - 1)[:k]] = False  # exactly k, also when many magnitudes are equal
        start = 0
        for name, p in targets:
            masks[name] = (p, keep[start:start + p.data.size].reshape(p.data.shape).astype(p.data.dtype))
            start += p.data.size
    elif scope == "layer":
        for name, p in targets:
            flat = np.abs(p.data).ravel()
            k = int(amount * flat.size)
            m = np.ones(flat.size, dtype=p.data.dtype)
            if k:
                m[np.argpartition(flat, k - 1)[:k]] = 0
            masks[name] = (p, m.reshape(p.data.shape))
    else:
        raise ValueError("scope must be 'layer' or 'global'")
    out = PruningMasks(masks)
    out.apply()
    return out


def n_m_sparsity(model: Module, n: int = 2, m: int = 4, params: Optional[Iterable] = None) -> PruningMasks:
    """Keep the ``n`` largest-magnitude weights in every group of ``m`` along the input axis.

    A layer whose input size is not a multiple of ``m`` stays dense, with a warning."""
    if not 0 < n <= m:
        raise ValueError("need 0 < n <= m")
    targets = list(params) if params is not None else prunable_parameters(model)
    masks = {}
    for name, p in targets:
        w = p.data.reshape(p.data.shape[0], -1)  # (out, in*kh*kw)
        if w.shape[1] % m:
            warnings.warn(f"{name} stays dense: its {w.shape[1]} inputs per output are not a multiple of {m}",
                          stacklevel=2)
            continue
        groups = np.abs(w).reshape(w.shape[0], -1, m)
        order = np.argsort(groups, axis=-1)
        mask = np.ones_like(groups)
        np.put_along_axis(mask, order[..., : m - n], 0, axis=-1)
        masks[name] = (p, mask.reshape(p.data.shape).astype(p.data.dtype))
    out = PruningMasks(masks)
    out.apply()
    return out


def sparsity_report(model: Module) -> dict:
    """Fraction of exactly-zero weights per prunable tensor and overall."""
    rows, zeros, total = {}, 0, 0
    for name, p in prunable_parameters(model):
        z = int((p.data == 0).sum())
        rows[name] = z / p.data.size
        zeros += z
        total += p.data.size
    rows["overall"] = zeros / max(total, 1)
    return rows


class GradualPruning(Callback):
    """Raise sparsity along ``s_t = target * (1 - (1 - t)^3)`` between ``start_epoch`` and ``end_epoch``."""

    def __init__(self, target: float, start_epoch: int = 0, end_epoch: int = 10, scope: str = "global",
                 every_n_steps: int = 50) -> None:
        self.target, self.start, self.end, self.scope = float(target), int(start_epoch), int(end_epoch), scope
        self.every = max(1, int(every_n_steps))
        self.masks: Optional[PruningMasks] = None
        self._epoch = 0
        self.history: list[tuple[int, float]] = []

    def amount(self, epoch_float: float) -> float:
        if epoch_float < self.start:
            return 0.0
        t = min(1.0, (epoch_float - self.start) / max(self.end - self.start, 1e-9))
        return self.target * (1 - (1 - t) ** 3)

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        self._epoch = epoch
        self._prune(trainer, float(epoch))

    def on_batch_end(self, trainer: Any, step: int, logs: dict) -> None:
        if self.masks is not None:
            self.masks.apply()  # keep pruned weights at zero after the optimizer step
        if step % self.every == 0:
            self._prune(trainer, self._epoch + 0.0)

    def on_fit_end(self, trainer: Any) -> None:
        self._prune(trainer, float(self.end))

    def _prune(self, trainer: Any, e: float) -> None:
        amt = self.amount(e)
        if amt > 0 and (self.masks is None or amt > self.masks.sparsity + 1e-6):
            self.masks = magnitude(trainer.model, min(amt, 0.999), scope=self.scope)
            self.history.append((trainer.global_step, self.masks.sparsity))


# --------------------------------------------------------------------------- #
# structured channel pruning
# --------------------------------------------------------------------------- #
_PASS = ("ReLU", "GELU", "SiLU", "Tanh", "Sigmoid", "LeakyReLU", "ELU", "Dropout", "Dropout2d", "Identity",
         "MaxPool2d", "AvgPool2d", "Mish", "Swish", "Hardswish", "ReLU6", "SELU", "Softplus")


def _keep(weight: np.ndarray, amount: float, multiple: int = 1) -> np.ndarray:
    out = weight.shape[0]
    n_keep = max(multiple, int(round(out * (1 - amount) / multiple)) * multiple)
    score = np.abs(weight.reshape(out, -1)).sum(1)
    return np.sort(np.argsort(-score, kind="stable")[:n_keep])


@no_grad()
def prune_channels(model: Sequential, amount: float, example_input: Any = None, exclude_last: bool = True,
                   round_to: int = 1) -> Sequential:
    """A copy of ``model`` with ``amount`` of the neurons / channels of each prunable layer removed.

    Every ``Linear``/``Conv2d`` whose output feeds another ``Linear``/``Conv2d`` (possibly through
    BatchNorm, activations, pooling, dropout or ``Flatten``) loses the lowest-L1 outputs; the next
    layer loses the matching inputs. The final layer keeps its outputs (``exclude_last``).
    ``example_input`` is needed when a ``Flatten`` sits between a convolution and a linear layer
    (to know the spatial size). ``round_to`` keeps channel counts multiples of that number.
    """
    import copy

    if not isinstance(model, Sequential):
        raise TypeError("prune_channels works on nn.Sequential models (nest them for larger architectures)")
    if not 0.0 <= amount < 1.0:
        raise ValueError("amount must be in [0, 1)")
    new = copy.deepcopy(model)
    mods = list(new._modules.items())
    spatial: dict[int, int] = {}
    if example_input is not None:  # record the spatial size entering each Flatten
        x = example_input if isinstance(example_input, Tensor) else Tensor(np.asarray(example_input))
        was = new.training
        new.eval()
        for i, (_, m) in enumerate(mods):
            if isinstance(m, Flatten) and x.ndim == 4:
                spatial[i] = x.shape[2] * x.shape[3]
            x = m(x)
        new.train(was)
    layer_idx = [i for i, (_, m) in enumerate(mods) if isinstance(m, (Linear, Conv2d))]
    last = layer_idx[-1] if layer_idx else -1
    for i in layer_idx:
        if exclude_last and i == last:
            continue
        m = mods[i][1]
        # find the next prunable consumer, walking through shape-preserving modules
        j, hw, ok = i + 1, 1, True
        bns = []
        while j < len(mods):
            mj = mods[j][1]
            if isinstance(mj, (Linear, Conv2d)):
                break
            if isinstance(mj, (BatchNorm1d, BatchNorm2d)):
                bns.append(mj)
            elif isinstance(mj, Flatten):
                if isinstance(m, Conv2d):
                    if j not in spatial:
                        raise ValueError("pass example_input to prune channels feeding a Flatten")
                    hw = spatial[j]
            elif type(mj).__name__ not in _PASS:
                ok = False
                break
            j += 1
        if not ok or j >= len(mods) or getattr(m, "groups", 1) != 1:
            continue
        nxt = mods[j][1]
        if getattr(nxt, "groups", 1) != 1:
            continue
        keep = _keep(m.weight.data, amount, round_to)
        m.weight = Parameter(m.weight.data[keep].copy())
        if m.bias is not None:
            m.bias = Parameter(m.bias.data[keep].copy())
        if isinstance(m, Linear):
            m.out_features = len(keep)
        else:
            m.out_channels = len(keep)
        for bn in bns:
            bn.weight = Parameter(bn.weight.data[keep].copy()) if bn.weight is not None else None
            bn.bias = Parameter(bn.bias.data[keep].copy()) if bn.bias is not None else None
            bn.running_mean.data = bn.running_mean.data[keep].copy()
            bn.running_var.data = bn.running_var.data[keep].copy()
            bn.num_features = len(keep)
        cols = (keep[:, None] * hw + np.arange(hw)[None, :]).ravel() if hw > 1 else keep
        nxt.weight = Parameter(nxt.weight.data[:, cols].copy())
        if isinstance(nxt, Linear):
            nxt.in_features = len(cols)
        else:
            nxt.in_channels = len(cols)
    return new
