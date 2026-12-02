"""Mixture-of-Experts feed-forward layer with top-k routing.

Implements the routing used by sparsely-gated MoE models (Shazeer et al. 2017; Switch
Transformer, Fedus et al. 2021; GShard; Mixtral): a linear router scores the experts for each
token, the top-``k`` experts process the token, and their outputs are combined with the
(renormalised) router probabilities. Auxiliary losses keep the experts balanced:

* load-balancing loss ``E * sum_i f_i * P_i`` (``f_i``: fraction of routing slots sent to
  expert ``i``, ``P_i``: mean router probability of expert ``i``) — 1.0 when perfectly balanced;
* router z-loss ``mean(logsumexp(logits)^2)`` (ST-MoE), which keeps router logits small.

After each forward pass ``moe.aux_loss`` holds ``aux_loss_coef * balance + z_loss_coef * z``;
add it to the training loss (``moe_aux_loss(model)`` sums it over all MoE layers).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ... import ops as _ops
from ..._state import RNG, STATE
from ..._tensor import Parameter, Tensor
from .. import functional as F
from .. import init
from .module import Module

__all__ = ["MoE", "moe_aux_loss"]


def _tracing() -> bool:
    from ...jit.tracer import Tracer

    return isinstance(STATE.observer, Tracer)


class MoE(Module):
    """Sparse Mixture-of-Experts FFN: ``(..., d_model) -> (..., d_model)``.

    Args:
        d_model: input / output size.
        d_hidden: hidden size of each expert.
        num_experts: number of experts ``E``.
        top_k: experts per token (1 = Switch, 2 = GShard / Mixtral).
        activation: ``"gelu"``, ``"relu"`` or ``"silu"``.
        gated: SwiGLU-style experts ``down(act(gate(x)) * up(x))`` (as in Mixtral / LLaMA).
        normalize_gates: rescale the top-k probabilities of each token to sum to 1.
        capacity_factor: if set, each expert takes at most
            ``ceil(capacity_factor * tokens * top_k / E)`` tokens per batch (first come, first
            served); the rest of that expert's slots are dropped (counted in ``self.dropped``).
        jitter: multiplicative uniform noise ``[1-jitter, 1+jitter]`` on router inputs in training.
        aux_loss_coef, z_loss_coef: weights of the balancing and router z-losses in ``aux_loss``.
        dispatch: ``"sparse"`` (each expert computes only its tokens — fast), ``"dense"`` (every
            expert computes every token, weighted by sparse gates — exportable), or ``"auto"``
            (dense while tracing/exporting, sparse otherwise). Both give the same results.

    Parameters are stacked per expert: ``w_in (E, d_model, d_hidden)``, ``w_out (E, d_hidden,
    d_model)`` (+ ``w_gate`` when gated, + biases), and ``router.weight (E, d_model)``.
    """

    def __init__(self, d_model: int, d_hidden: int, num_experts: int = 8, top_k: int = 2,
                 activation: str = "gelu", gated: bool = False, bias: bool = True, normalize_gates: bool = True,
                 capacity_factor: Optional[float] = None, jitter: float = 0.0, aux_loss_coef: float = 1e-2,
                 z_loss_coef: float = 1e-3, dispatch: str = "auto") -> None:
        super().__init__()
        from .layers import Linear

        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k must be in [1, num_experts={num_experts}], got {top_k}")
        if activation not in ("gelu", "relu", "silu"):
            raise ValueError("activation must be 'gelu', 'relu' or 'silu'")
        if dispatch not in ("auto", "sparse", "dense"):
            raise ValueError("dispatch must be 'auto', 'sparse' or 'dense'")
        self.d_model, self.d_hidden = int(d_model), int(d_hidden)
        self.num_experts, self.top_k = int(num_experts), int(top_k)
        self.activation, self.gated, self.normalize_gates = activation, bool(gated), bool(normalize_gates)
        self.capacity_factor, self.jitter, self.dispatch = capacity_factor, float(jitter), dispatch
        self.aux_loss_coef, self.z_loss_coef = float(aux_loss_coef), float(z_loss_coef)
        e, d, h = self.num_experts, self.d_model, self.d_hidden
        self.router = Linear(d, e, bias=False)
        self.w_in = Parameter(np.empty((e, d, h), np.float32))
        self.w_gate = Parameter(np.empty((e, d, h), np.float32)) if gated else None
        if not gated:
            self.register_parameter("w_gate", None)
        self.w_out = Parameter(np.empty((e, h, d), np.float32))
        self.b_in = Parameter(np.zeros((e, h), np.float32)) if bias else None
        self.b_out = Parameter(np.zeros((e, d), np.float32)) if bias else None
        if not bias:
            self.register_parameter("b_in", None)
            self.register_parameter("b_out", None)
        self.reset_parameters()
        self.aux_loss: Optional[Tensor] = None
        self.load: Optional[np.ndarray] = None  # fraction of routing slots per expert (last batch)
        self.dropped = 0

    def reset_parameters(self) -> None:
        for w, fan_in in ((self.w_in, self.d_model), (self.w_gate, self.d_model), (self.w_out, self.d_hidden)):
            if w is not None:
                bound = 1.0 / math.sqrt(fan_in)
                init.uniform_(w, -bound, bound)
        init.normal_(self.router.weight, 0.0, 0.02)

    def _act(self, x: Tensor) -> Tensor:
        return F.gelu(x) if self.activation == "gelu" else (F.relu(x) if self.activation == "relu" else F.silu(x))

    def _expert(self, x: Tensor, e: int) -> Tensor:
        h = x @ self.w_in[e]
        if self.b_in is not None:
            h = h + self.b_in[e]
        h = self._act(h)
        if self.w_gate is not None:
            h = h * (x @ self.w_gate[e])
        y = h @ self.w_out[e]
        return y + self.b_out[e] if self.b_out is not None else y

    def capacity(self, n_tokens: int) -> Optional[int]:
        if self.capacity_factor is None:
            return None
        return max(1, int(math.ceil(self.capacity_factor * n_tokens * self.top_k / self.num_experts)))

    def forward(self, x: Tensor) -> Tensor:
        lead, d = x.shape[:-1], x.shape[-1]
        flat = x.reshape((-1, d))
        n = flat.shape[0]
        e, k = self.num_experts, self.top_k
        router_in = flat
        if self.training and self.jitter > 0:
            noise = RNG.generator.uniform(1 - self.jitter, 1 + self.jitter, size=flat.shape).astype(flat.dtype)
            router_in = flat * Tensor(noise)
        logits = self.router(router_in)  # (N, E)
        probs = _ops.softmax(logits, axis=-1)
        top_p, top_i = _ops.topk(probs, k, axis=-1)  # (N, k)
        gates = top_p / top_p.sum(axis=-1, keepdims=True) if self.normalize_gates else top_p
        slots = _ops.one_hot(top_i, e, dtype=flat.dtype)  # (N, k, E), constant w.r.t. gradients
        assigned = slots.sum(axis=1)  # (N, E): 1 where the token goes to the expert
        cap = self.capacity(n)
        keep = None
        if cap is not None:
            pos = _ops.cumsum(assigned, axis=0) * assigned  # 1-based arrival order per expert
            keep = (pos <= cap).astype(flat.dtype) * assigned

        # auxiliary losses (Switch balance + ST-MoE z-loss)
        frac = assigned.mean(axis=0) / k
        balance = (frac.detach() * probs.mean(axis=0)).sum() * e
        z = (_ops.logsumexp(logits, axis=-1) ** 2).mean()
        self.aux_loss = balance * self.aux_loss_coef + z * self.z_loss_coef

        dense = self.dispatch == "dense" or (self.dispatch == "auto" and _tracing())
        if not _tracing():
            a = assigned.numpy()
            kept = keep.numpy() if keep is not None else a
            self.load = a.sum(axis=0) / max(n * k, 1)
            self.dropped = int(a.sum() - kept.sum())
        if dense:
            combine = (slots * gates.reshape((n, k, 1))).sum(axis=1)  # (N, E)
            if keep is not None:
                combine = combine * keep
            h = _ops.einsum("nd,edh->neh", flat, self.w_in)
            if self.b_in is not None:
                h = h + self.b_in
            h = self._act(h)
            if self.w_gate is not None:
                h = h * _ops.einsum("nd,edh->neh", flat, self.w_gate)
            y = _ops.einsum("neh,ehd->ned", h, self.w_out)
            if self.b_out is not None:
                y = y + self.b_out
            out = _ops.einsum("ne,ned->nd", combine, y)
        else:
            idx = top_i.numpy()
            keep_np = keep.numpy() if keep is not None else None
            rows_all, parts = [], []
            for ex in range(e):
                rows, slot = np.nonzero(idx == ex)  # rows ascending: first come, first served
                if keep_np is not None:
                    ok = keep_np[rows, ex] > 0
                    rows, slot = rows[ok], slot[ok]
                if rows.size == 0:
                    continue
                g = gates[rows, slot].reshape((-1, 1))
                parts.append(self._expert(flat[rows], ex) * g)
                rows_all.append(rows)
            if not parts:
                out = flat * 0
            else:
                rows = np.concatenate(rows_all)
                src = _ops.concatenate(parts, axis=0)
                index = Tensor(np.broadcast_to(rows[:, None], (rows.size, d)).copy())
                out = _ops.scatter_add(_ops.zeros((n, d), dtype=src.dtype), 0, index, src)
        return out.reshape(tuple(lead) + (d,))

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, d_hidden={self.d_hidden}, num_experts={self.num_experts}, "
                f"top_k={self.top_k}, gated={self.gated}, capacity_factor={self.capacity_factor}")


def moe_aux_loss(model: Module) -> Tensor:
    """Sum of ``aux_loss`` over every :class:`MoE` layer of ``model`` (from the last forward pass)."""
    total: Any = 0.0
    for m in model.modules():
        if isinstance(m, MoE) and m.aux_loss is not None:
            total = total + m.aux_loss
    return total if isinstance(total, Tensor) else Tensor(np.asarray(total, np.float32))
