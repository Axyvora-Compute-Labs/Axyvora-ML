"""Optimizer base class (PyTorch-compatible ``param_groups`` / ``state_dict`` API)."""

from __future__ import annotations

import copy
from typing import Any, Callable, Iterable, Optional, Union

import numpy as np

from .._state import STATE, enable_grad, no_grad
from .._tensor import Tensor

__all__ = ["Optimizer"]

ParamsT = Union[Iterable[Tensor], Iterable[dict]]


class Optimizer:
    """Base class: holds ``param_groups`` (lists of params + hyper-parameters) and
    per-parameter ``state``.  Sub-classes implement :meth:`_update`.
    """

    def __init__(self, params: ParamsT, defaults: dict) -> None:
        self.defaults = dict(defaults)
        self.state: dict[Tensor, dict] = {}
        self.param_groups: list[dict] = []
        params = list(params)
        if not params:
            raise ValueError("optimizer got an empty parameter list")
        if not isinstance(params[0], dict):
            params = [{"params": params}]
        for group in params:
            self.add_param_group(group)

    def add_param_group(self, group: dict) -> None:
        group = dict(group)
        ps = group["params"]
        ps = [ps] if isinstance(ps, Tensor) else list(ps)
        seen = {id(p) for g in self.param_groups for p in g["params"]}
        for p in ps:
            if not isinstance(p, Tensor):
                raise TypeError(f"optimizer can only optimize Tensors, got {type(p).__name__}")
            if not p.is_leaf:
                raise ValueError("can't optimize a non-leaf Tensor")
            if id(p) in seen:
                raise ValueError("some parameters appear in more than one parameter group")
        for k, v in self.defaults.items():
            group.setdefault(k, v)
        group["params"] = ps
        self.param_groups.append(group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for g in self.param_groups:
            for p in g["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.data[...] = 0

    def step(self, closure: Optional[Callable[[], Any]] = None) -> Any:
        """Perform one optimisation step. ``closure`` re-evaluates the loss if given."""
        obs = STATE.observer
        if obs is not None:
            obs.side_effect(f"{type(self).__name__}.step()")
        loss = None
        if closure is not None:
            with enable_grad():
                loss = closure()
        with no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.data
                    if g.dtype != p.data.dtype:
                        g = g.astype(p.data.dtype)
                    if group.get("maximize", False):
                        g = -g
                    state = self.state.setdefault(p, {})
                    self._update(p, g, state, group)
                    p._version += 1
        return loss

    def _update(self, p: Tensor, g: np.ndarray, state: dict, group: dict) -> None:  # pragma: no cover
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # serialisation
    # ------------------------------------------------------------------ #
    def _index(self) -> dict[int, int]:
        idx: dict[int, int] = {}
        for g in self.param_groups:
            for p in g["params"]:
                if id(p) not in idx:
                    idx[id(p)] = len(idx)
        return idx

    def state_dict(self) -> dict:
        idx = self._index()
        state = {}
        for g in self.param_groups:
            for p in g["params"]:
                if p in self.state:
                    state[idx[id(p)]] = {k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v))
                                         for k, v in self.state[p].items()}
        groups = []
        for g in self.param_groups:
            entry = {k: v for k, v in g.items() if k != "params"}
            entry["params"] = [idx[id(p)] for p in g["params"]]
            groups.append(entry)
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, state_dict: dict) -> None:
        groups = state_dict["param_groups"]
        if len(groups) != len(self.param_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        id_to_param = {}
        for saved, own in zip(groups, self.param_groups):
            if len(saved["params"]) != len(own["params"]):
                raise ValueError("loaded state dict contains a parameter group that doesn't match the size "
                                 "of optimizer's group")
            for i, p in zip(saved["params"], own["params"]):
                id_to_param[int(i)] = p
            for k, v in saved.items():
                if k != "params":
                    own[k] = v
        self.state = {}
        for i, st in state_dict["state"].items():
            p = id_to_param[int(i)]
            self.state[p] = {k: (np.array(v, dtype=p.dtype) if isinstance(v, np.ndarray) and v.shape == p.shape
                                 else (np.array(v) if isinstance(v, np.ndarray) else v))
                             for k, v in st.items()}

    def __repr__(self) -> str:
        lines = [type(self).__name__ + " ("]
        for i, g in enumerate(self.param_groups):
            lines.append(f"Parameter Group {i}")
            for k in sorted(g):
                if k != "params":
                    lines.append(f"    {k}: {g[k]}")
        lines.append(")")
        return "\n".join(lines)
