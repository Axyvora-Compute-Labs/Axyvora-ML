"""Low-rank adaptation (LoRA, Hu et al. 2021) with multiple named adapters.

``apply_lora(model, targets=["q_proj", "v_proj"], r=8, alpha=16)`` wraps every
matching ``nn.Linear`` in a :class:`LoRALinear`::

    y = x W^T + b + (alpha / r) * dropout(x) A^T B^T,   A: (r, in), B: (out, r)

``B`` starts at zero, so the wrapped model initially computes exactly what the
base model computes. Base weights are frozen; only the adapter matrices train.
Adapters can be saved alone (a few KB-MB), loaded onto a fresh base model,
switched, disabled, or merged into the base weights for zero-overhead
inference and export.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
from typing import Any, Iterator, Optional, Sequence, Union

import numpy as np

from .._tensor import Parameter, Tensor
from ..nn import functional as F
from ..nn import init
from ..nn.modules.layers import Linear
from ..nn.modules.module import Module, ModuleDict
from ..serialization import load_safetensors, save_safetensors

__all__ = ["LoRALinear", "LoRAConfig", "apply_lora", "lora_modules", "lora_state_dict", "mark_only_lora_trainable",
           "merge_lora", "unmerge_lora", "merge_and_unload", "save_adapter", "load_adapter", "set_adapter",
           "disable_adapters", "add_adapter", "delete_adapter", "multi_adapter_batch"]

ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


class LoRAConfig:
    """Hyper-parameters of one adapter (JSON-serialisable)."""

    def __init__(self, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,
                 targets: Union[str, Sequence[str]] = ("q_proj", "v_proj")) -> None:
        if r < 1:
            raise ValueError("LoRA rank r must be >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.r, self.alpha, self.dropout = int(r), float(alpha), float(dropout)
        self.targets = [targets] if isinstance(targets, str) else list(targets)

    @property
    def scaling(self) -> float:
        return self.alpha / self.r

    def to_dict(self) -> dict:
        return {"r": self.r, "alpha": self.alpha, "dropout": self.dropout, "targets": self.targets,
                "format": "axyvora-lora/1"}

    @classmethod
    def from_dict(cls, d: dict) -> "LoRAConfig":
        return cls(d["r"], d["alpha"], d.get("dropout", 0.0), d["targets"])


class _Adapter(Module):
    def __init__(self, in_features: int, out_features: int, cfg: LoRAConfig, dtype: Any) -> None:
        super().__init__()
        self.lora_A = Parameter(np.zeros((cfg.r, in_features), dtype=dtype))
        self.lora_B = Parameter(np.zeros((out_features, cfg.r), dtype=dtype))
        init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling, self.dropout = cfg.scaling, cfg.dropout

    def delta(self, x: Tensor, training: bool) -> Tensor:
        if self.dropout > 0 and training:
            x = F.dropout(x, self.dropout, True)
        return F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling

    def weight_delta(self) -> np.ndarray:
        return (self.lora_B.numpy() @ self.lora_A.numpy()) * self.scaling


class LoRALinear(Module):
    """A frozen ``Linear`` plus any number of named low-rank adapters (one active at a time)."""

    def __init__(self, base: Linear, cfg: Optional[LoRAConfig] = None, adapter_name: str = "default") -> None:
        super().__init__()
        if not isinstance(base, Linear):
            raise TypeError(f"LoRA can only wrap nn.Linear, got {type(base).__name__}")
        self.base = base
        self.adapters = ModuleDict()
        self.active: Optional[str] = None
        self.merged: Optional[str] = None
        #: per-row adapter names for multi-adapter batches (``None`` = base model only), see
        #: :func:`multi_adapter_batch`; rows are the leading axes of the input flattened
        self.row_adapters: Optional[np.ndarray] = None
        base.weight.requires_grad_(False)
        if base.bias is not None:
            base.bias.requires_grad_(False)
        if cfg is not None:
            self.add(adapter_name, cfg)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[Tensor]:
        return self.base.bias

    def add(self, name: str, cfg: LoRAConfig) -> None:
        if name in self.adapters:
            raise ValueError(f"adapter {name!r} already exists")
        self.adapters[name] = _Adapter(self.in_features, self.out_features, cfg, self.base.weight.dtype)
        if self.active is None:
            self.active = name

    def remove(self, name: str) -> None:
        if self.merged == name:
            self.unmerge()
        del self.adapters._modules[name]
        if self.active == name:
            self.active = next(iter(self.adapters._modules), None)

    def merge(self) -> None:
        """Fold the active adapter into the base weight (inference without extra matmuls)."""
        if self.merged is not None:
            if self.merged == self.active:
                return
            self.unmerge()
        if self.active is None:
            return
        self.base.weight.data = self.base.weight.data + self.adapters[self.active].weight_delta().astype(
            self.base.weight.dtype)
        self.merged = self.active

    def unmerge(self) -> None:
        if self.merged is None:
            return
        self.base.weight.data = self.base.weight.data - self.adapters[self.merged].weight_delta().astype(
            self.base.weight.dtype)
        self.merged = None

    def _forward_rows(self, x: Tensor, names: np.ndarray) -> Tensor:
        """Each row uses its own adapter (S-LoRA / Punica style segmented computation)."""
        from .. import ops as _ops

        if self.merged is not None:
            raise RuntimeError("multi-adapter batches need unmerged adapters; call unmerge_lora(model)")
        y = self.base(x)
        lead = x.shape[:-1]
        flat = x.reshape((-1, x.shape[-1]))
        if names.shape[0] != flat.shape[0]:
            raise ValueError(f"row_adapters has {names.shape[0]} rows, the input has {flat.shape[0]}")
        rows_all, parts = [], []
        for name in {n for n in names.tolist() if n is not None}:
            if name not in self.adapters:  # this adapter does not target this layer
                continue
            rows = np.flatnonzero(names == name)
            parts.append(self.adapters[name].delta(flat[_ops.as_tensor(rows)], False))
            rows_all.append(rows)
        if not parts:
            return y
        rows = np.concatenate(rows_all)
        src = _ops.concatenate(parts, axis=0)
        index = _ops.as_tensor(np.broadcast_to(rows[:, None], (rows.size, self.out_features)).copy())
        delta = _ops.scatter_add(_ops.zeros((flat.shape[0], self.out_features), dtype=src.dtype), 0, index, src)
        return y + delta.reshape(tuple(lead) + (self.out_features,)).astype(y.dtype)

    def forward(self, x: Tensor) -> Tensor:
        if self.row_adapters is not None:
            return self._forward_rows(x, self.row_adapters)
        y = self.base(x)
        if self.active is not None and self.merged is None:
            y = y + self.adapters[self.active].delta(x, self.training)
        elif self.merged is not None and self.merged != self.active:
            raise RuntimeError("adapter merged into the weights differs from the active adapter; call unmerge()")
        return y

    def extra_repr(self) -> str:
        names = list(self.adapters._modules)
        return f"in={self.in_features}, out={self.out_features}, adapters={names}, active={self.active!r}"


# --------------------------------------------------------------------------- #
# model-level helpers
# --------------------------------------------------------------------------- #
def _matches(name: str, targets: Sequence[str]) -> bool:
    for t in targets:
        if t.startswith("re:"):
            if re.fullmatch(t[3:], name):
                return True
        elif name == t or name.endswith("." + t):
            return True
    return False


def lora_modules(model: Module) -> Iterator[tuple[str, LoRALinear]]:
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            yield name, m


def apply_lora(model: Module, targets: Union[str, Sequence[str]] = ("q_proj", "v_proj"), r: int = 8,
               alpha: float = 16.0, dropout: float = 0.0, adapter_name: str = "default",
               freeze_base: bool = True) -> Module:
    """Add a LoRA adapter to every ``Linear`` whose qualified name matches ``targets`` (in place).

    ``targets`` entries match a module name exactly or as a suffix (``"q_proj"``
    matches ``layers.0.attn.q_proj``); prefix with ``"re:"`` for a full regex. Linears
    already wrapped get an additional named adapter. With ``freeze_base`` every
    non-LoRA parameter of the model is frozen.
    """
    cfg = LoRAConfig(r, alpha, dropout, targets)
    found = 0
    before = list(lora_modules(model))
    if any(adapter_name in m.adapters for _, m in before):
        raise ValueError(f"adapter {adapter_name!r} already exists")
    in_use = any(m.active is not None for _, m in before)
    for name, module in list(model.named_modules()):
        for child_name, child in list(module._modules.items()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, LoRALinear) and _matches(full, cfg.targets):
                child.add(adapter_name, cfg)
                found += 1
            elif isinstance(child, Linear) and _matches(full, cfg.targets):
                module._modules[child_name] = LoRALinear(child, cfg, adapter_name)
                found += 1
    if not found:
        raise ValueError(f"no nn.Linear module matches {cfg.targets}")
    if in_use:  # another adapter is active: layers it does not cover must not run the new one with it
        for _, m in lora_modules(model):
            if m.active == adapter_name:
                m.active = None
    model.__dict__.setdefault("_lora_configs", {})[adapter_name] = cfg
    if freeze_base:
        mark_only_lora_trainable(model)
    return model


def mark_only_lora_trainable(model: Module) -> None:
    for name, p in model.named_parameters():
        p.requires_grad_(".lora_A" in name or ".lora_B" in name)


def lora_state_dict(model: Module, adapter_name: str = "default") -> dict[str, np.ndarray]:
    """Adapter weights only, keyed by the base module's qualified name."""
    out = {}
    for name, m in lora_modules(model):
        if adapter_name in m.adapters:
            a = m.adapters[adapter_name]
            out[f"{name}.lora_A"] = a.lora_A.numpy().copy()
            out[f"{name}.lora_B"] = a.lora_B.numpy().copy()
    return out


def set_adapter(model: Module, adapter_name: Optional[str]) -> None:
    """Activate ``adapter_name`` (``None`` = base model only). Layers it does not target run the base weights."""
    layers = [m for _, m in lora_modules(model)]
    if adapter_name is not None and not any(adapter_name in m.adapters for m in layers):
        raise KeyError(f"the model has no adapter {adapter_name!r}")
    for m in layers:
        m.active = adapter_name if adapter_name in m.adapters else None


def add_adapter(model: Module, adapter_name: str, **kwargs: Any) -> Module:
    """Alias of :func:`apply_lora` for adding a further named adapter."""
    return apply_lora(model, adapter_name=adapter_name, **kwargs)


def delete_adapter(model: Module, adapter_name: str) -> None:
    for _, m in lora_modules(model):
        if adapter_name in m.adapters:
            m.remove(adapter_name)
    model.__dict__.get("_lora_configs", {}).pop(adapter_name, None)


@contextlib.contextmanager
def disable_adapters(model: Module) -> Iterator[None]:
    """Temporarily run the base model (e.g. for a reference / KL term)."""
    saved = [(m, m.active) for _, m in lora_modules(model)]
    if any(m.merged is not None for m, _ in saved):
        raise RuntimeError("cannot disable adapters while one is merged; call unmerge_lora() first")
    for m, _ in saved:
        m.active = None
    try:
        yield
    finally:
        for m, active in saved:
            m.active = active


def merge_lora(model: Module) -> None:
    for _, m in lora_modules(model):
        m.merge()


def unmerge_lora(model: Module) -> None:
    for _, m in lora_modules(model):
        m.unmerge()


def merge_and_unload(model: Module) -> Module:
    """Merge the active adapters and replace every ``LoRALinear`` by its plain ``Linear`` (in place)."""
    for _, module in list(model.named_modules()):
        for child_name, child in list(module._modules.items()):
            if isinstance(child, LoRALinear):
                child.merge()
                base = child.base
                base.weight.requires_grad_(True)
                if base.bias is not None:
                    base.bias.requires_grad_(True)
                module._modules[child_name] = base
    model.__dict__.pop("_lora_configs", None)
    return model


def save_adapter(model: Module, path: Union[str, os.PathLike], adapter_name: str = "default") -> None:
    """Write ``adapter_config.json`` + ``adapter_model.safetensors`` to directory ``path``."""
    cfg = model.__dict__.get("_lora_configs", {}).get(adapter_name)
    if cfg is None:
        raise KeyError(f"model has no adapter {adapter_name!r}")
    path = os.fspath(path)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, ADAPTER_CONFIG), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    save_safetensors(lora_state_dict(model, adapter_name), os.path.join(path, ADAPTER_WEIGHTS))


def load_adapter(model: Module, path: Union[str, os.PathLike], adapter_name: str = "default",
                 activate: bool = True) -> Module:
    """Attach an adapter saved with :func:`save_adapter` to (a fresh copy of) its base model."""
    path = os.fspath(path)
    with open(os.path.join(path, ADAPTER_CONFIG), encoding="utf-8") as f:
        cfg = LoRAConfig.from_dict(json.load(f))
    weights = load_safetensors(os.path.join(path, ADAPTER_WEIGHTS))
    apply_lora(model, cfg.targets, cfg.r, cfg.alpha, cfg.dropout, adapter_name=adapter_name)
    layers = dict(lora_modules(model))
    seen = set()
    for key, arr in weights.items():
        mod_name, which = key.rsplit(".", 1)
        if mod_name not in layers or adapter_name not in layers[mod_name].adapters:
            raise KeyError(f"adapter tensor {key!r} has no matching LoRA layer in the model")
        p = getattr(layers[mod_name].adapters[adapter_name], which)
        if p.shape != arr.shape:
            raise ValueError(f"{key}: adapter shape {arr.shape} != layer shape {p.shape}")
        p.data = arr.astype(p.dtype)
        seen.add(mod_name)
    missing = [n for n, m in layers.items() if adapter_name in m.adapters and n not in seen]
    if missing:
        raise KeyError(f"adapter file has no weights for layers {missing[:5]}")
    if activate:
        set_adapter(model, adapter_name)
    return model


class multi_adapter_batch:  # noqa: N801 - context manager
    """Serve several LoRA adapters in one batch: ``rows`` names the adapter of each input row.

    ::

        with multi_adapter_batch(model, ["math", None, "code", "math"]):   # row i of the (flattened) batch
            logits = model(ids)

    Rows with ``None`` use the base model. Each adapter's low-rank delta is computed only on its
    own rows, so the cost grows with the number of rows, not with batch size × adapters.
    """

    def __init__(self, model: Module, rows: Sequence[Optional[str]]) -> None:
        self.model, self.rows = model, np.asarray(list(rows), dtype=object)

    def __enter__(self) -> Module:
        known = {n for _, m in lora_modules(self.model) for n in m.adapters._modules}
        unknown = {n for n in self.rows.tolist() if n is not None} - known
        if unknown:
            raise KeyError(f"unknown LoRA adapter {sorted(unknown)[0]!r}; available: {sorted(known)}")
        for _, m in lora_modules(self.model):
            m.row_adapters = self.rows
        return self.model

    def __exit__(self, *exc: Any) -> None:
        for _, m in lora_modules(self.model):
            m.row_adapters = None
