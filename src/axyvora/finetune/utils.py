"""Parameter freezing and pretrained-weight loading for any ``nn.Module``."""

from __future__ import annotations

import os
import re
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from ..nn.modules.module import Module
from ..serialization import load, load_safetensors

__all__ = ["freeze", "unfreeze", "trainable_parameters", "count_parameters", "load_pretrained"]

Patterns = Optional[Union[str, Sequence[str]]]


def _select(model: Module, patterns: Patterns):
    if patterns is None:
        return list(model.named_parameters())
    pats = [patterns] if isinstance(patterns, str) else list(patterns)
    regs = [re.compile(p) for p in pats]
    return [(n, p) for n, p in model.named_parameters() if any(r.search(n) for r in regs)]


def freeze(model: Module, patterns: Patterns = None) -> int:
    """Stop gradients for parameters whose name matches any regex in ``patterns`` (all if None).

    Returns the number of tensors frozen."""
    sel = _select(model, patterns)
    for _, p in sel:
        p.requires_grad_(False)
    return len(sel)


def unfreeze(model: Module, patterns: Patterns = None) -> int:
    sel = _select(model, patterns)
    for _, p in sel:
        p.requires_grad_(True)
    return len(sel)


def trainable_parameters(model: Module) -> list:
    return [p for p in model.parameters() if p.requires_grad]


def count_parameters(model: Module, trainable_only: bool = False) -> int:
    return int(sum(p.data.size for p in model.parameters() if p.requires_grad or not trainable_only))


def load_pretrained(model: Module, source: Union[str, dict], strict: bool = True,
                    rename: Optional[Callable[[str], Optional[str]]] = None,
                    dtype: Any = None) -> dict[str, list]:
    """Load weights from a ``.safetensors`` / ``ax.save`` checkpoint or a dict into ``model``.

    ``rename`` maps checkpoint names to model names (return ``None`` to skip a
    tensor). Shapes are checked. With ``strict=False`` missing/unexpected names
    are reported instead of raising. Returns ``{"missing": [...], "unexpected": [...]}``.
    """
    if isinstance(source, dict):
        state = source
    else:
        path = os.fspath(source)
        if path.endswith(".safetensors"):
            state = load_safetensors(path)
        else:
            obj = load(path)
            state = obj.get("model", obj) if isinstance(obj, dict) else obj
    if rename is not None:
        state = {new: v for k, v in state.items() if (new := rename(k)) is not None}
    targets = dict(model.state_dict(keep_vars=True))
    missing = sorted(set(targets) - set(state))
    unexpected = sorted(set(state) - set(targets))
    if strict and (missing or unexpected):
        raise KeyError(f"state mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
    for name in set(targets) & set(state):
        t = targets[name]
        arr = np.asarray(state[name].numpy() if hasattr(state[name], "numpy") else state[name])
        if arr.shape != t.shape:
            raise ValueError(f"{name}: checkpoint shape {arr.shape} != model shape {t.shape}")
        t.data = np.ascontiguousarray(arr.astype(dtype or t.dtype, copy=False))
    return {"missing": missing, "unexpected": unexpected}
