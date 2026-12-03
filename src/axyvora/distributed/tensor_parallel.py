"""Tensor (model) parallelism, Megatron-LM style, over an Axyvora process group.

Matrix multiplications are split across ``world_size`` ranks so a model's weights and compute
are divided between devices or processes:

* :class:`ColumnParallelLinear` — each rank holds a slice of the *output* features;
* :class:`RowParallelLinear` — each rank holds a slice of the *input* features; the partial
  results are summed with one all-reduce.

A column-parallel layer followed by a row-parallel one (an MLP, or attention with the heads
split) needs a single all-reduce in the forward pass and one in the backward pass
(Shoeybi et al. 2019)::

    ax.distributed.launch(worker, nprocs=4)

    def worker():
        model = build_model()                          # same weights on every rank (same seed / checkpoint)
        tp = tensor_parallel.parallelize_llm(model)    # CausalLM: q/k/v/gate/up column-, o/down row-parallel
        logits = tp(ids)                               # identical on every rank, equal to the unsharded model
        loss.backward()                                # gradients of each rank's shard

The communication runs through :mod:`axyvora.distributed` (TCP ring all-reduce between
processes). Each rank may place its shard on its own GPU (``tp.to("cuda:<rank>")``); the
collectives copy through host memory, so multi-GPU runs work but are bandwidth-limited compared
with NCCL. Ranks must hold identical copies of the non-parallel parameters (embeddings, norms).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

import numpy as np

from .._tensor import Function, Parameter, Tensor
from ..nn import functional as F
from ..nn.modules.layers import Linear
from ..nn.modules.module import Module

__all__ = ["ColumnParallelLinear", "RowParallelLinear", "copy_to_parallel_region", "reduce_from_parallel_region",
           "gather_from_parallel_region", "parallelize_llm", "parallelize_mlp", "shard"]


def _rank_world() -> tuple[int, int]:
    from . import get_rank, get_world_size, is_initialized

    return (get_rank(), get_world_size()) if is_initialized() else (0, 1)


class _Copy(Function):
    """Identity forward; all-reduce of the gradient in backward (inputs of column-parallel layers)."""

    op_name = "TPCopy"

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        return (_Reduce.apply(g),)


class _Reduce(Function):
    """All-reduce (sum) forward; identity backward (outputs of row-parallel layers)."""

    op_name = "TPReduce"

    @staticmethod
    def forward(ctx, x):
        from . import all_reduce

        return all_reduce(np.ascontiguousarray(x)) if _rank_world()[1] > 1 else x

    @staticmethod
    def backward(ctx, g):
        return (g,)


class _Gather(Function):
    """Concatenate every rank's last-axis shard forward; keep this rank's slice in backward."""

    op_name = "TPGather"

    @staticmethod
    def forward(ctx, x):
        from . import all_gather

        if _rank_world()[1] == 1:
            return x
        return np.concatenate(all_gather(np.ascontiguousarray(x)), axis=-1)

    @staticmethod
    def backward(ctx, g):
        rank, world = _rank_world()
        n = g.shape[-1] // world
        return (g[..., rank * n:(rank + 1) * n],)


def copy_to_parallel_region(x: Tensor) -> Tensor:
    return _Copy.apply(x)


def reduce_from_parallel_region(x: Tensor) -> Tensor:
    return _Reduce.apply(x)


def gather_from_parallel_region(x: Tensor) -> Tensor:
    return _Gather.apply(x)


def shard(array: np.ndarray, axis: int, rank: Optional[int] = None, world: Optional[int] = None) -> np.ndarray:
    """This rank's contiguous slice of ``array`` along ``axis`` (the size must divide evenly)."""
    r, w = _rank_world()
    rank, world = (r if rank is None else rank), (w if world is None else world)
    size = array.shape[axis]
    if size % world:
        raise ValueError(f"dimension {size} (axis {axis}) is not divisible by the tensor-parallel size {world}")
    n = size // world
    return np.take(array, np.arange(rank * n, (rank + 1) * n), axis=axis).copy()


class ColumnParallelLinear(Module):
    """``y = x @ W.T + b`` with ``W``'s rows (output features) split across ranks.

    The local output holds ``out_features / world`` features; ``gather_output=True`` concatenates
    them so every rank gets the full output.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True, gather_output: bool = False) -> None:
        super().__init__()
        rank, world = _rank_world()
        if out_features % world:
            raise ValueError(f"out_features ({out_features}) must be divisible by the world size ({world})")
        self.in_features, self.out_features, self.gather_output = in_features, out_features, gather_output
        local = Linear(in_features, out_features // world, bias=bias)
        self.weight, self.bias = local.weight, local.bias
        if not bias:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: Linear, gather_output: bool = False) -> "ColumnParallelLinear":
        m = cls(linear.in_features, linear.out_features, linear.bias is not None, gather_output)
        m.weight = Parameter(shard(linear.weight.numpy(), 0))
        if linear.bias is not None:
            m.bias = Parameter(shard(linear.bias.numpy(), 0))
        return m

    def forward(self, x: Tensor) -> Tensor:
        y = F.linear(copy_to_parallel_region(x), self.weight, self.bias)
        return gather_from_parallel_region(y) if self.gather_output else y

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features} (local {self.weight.shape[0]})"


class RowParallelLinear(Module):
    """``y = x @ W.T + b`` with ``W``'s columns (input features) split across ranks.

    The input is expected already split along its last axis (``input_is_parallel``), as produced
    by a preceding :class:`ColumnParallelLinear`; partial products are summed with an all-reduce.
    The bias is replicated and added once, after the reduction.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True, input_is_parallel: bool = True) -> None:
        super().__init__()
        rank, world = _rank_world()
        if in_features % world:
            raise ValueError(f"in_features ({in_features}) must be divisible by the world size ({world})")
        self.in_features, self.out_features, self.input_is_parallel = in_features, out_features, input_is_parallel
        local = Linear(in_features // world, out_features, bias=bias)
        self.weight, self.bias = local.weight, local.bias
        if not bias:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: Linear) -> "RowParallelLinear":
        m = cls(linear.in_features, linear.out_features, linear.bias is not None)
        m.weight = Parameter(shard(linear.weight.numpy(), 1))
        if linear.bias is not None:
            m.bias = Parameter(linear.bias.numpy().copy())
        return m

    def forward(self, x: Tensor) -> Tensor:
        if not self.input_is_parallel:
            rank, world = _rank_world()
            n = x.shape[-1] // world
            x = x[..., rank * n:(rank + 1) * n]
        y = reduce_from_parallel_region(F.linear(x, self.weight))
        return y + self.bias if self.bias is not None else y

    def extra_repr(self) -> str:
        return f"in={self.in_features} (local {self.weight.shape[1]}), out={self.out_features}"


def parallelize_mlp(model: Module, pairs: Optional[list] = None) -> Module:
    """Turn ``(first, second)`` Linear pairs into column- / row-parallel layers, in place.

    ``pairs`` lists attribute paths, e.g. ``[("0", "2")]`` for ``Sequential(Linear, act, Linear)``.
    """
    for a, b in pairs or []:
        parent_a, name_a = _parent(model, a)
        parent_b, name_b = _parent(model, b)
        _replace(parent_a, name_a, ColumnParallelLinear.from_linear(getattr(parent_a, name_a)))
        _replace(parent_b, name_b, RowParallelLinear.from_linear(getattr(parent_b, name_b)))
    return model


def _replace(parent: Module, name: str, new: Module) -> None:
    """Swap a child module keeping its position (``Sequential`` runs children in registration order)."""
    if name in parent._modules:
        parent._modules[name] = new
    else:
        setattr(parent, name, new)


def _parent(model: Module, path: str) -> tuple[Module, str]:
    parts = path.split(".")
    m = model
    for p in parts[:-1]:
        m = getattr(m, p)
    return m, parts[-1]


def parallelize_llm(model: Any) -> Any:
    """Shard a :class:`~axyvora.llm.CausalLM` over the process group, in place, and return it.

    Attention heads and MLP hidden units are split across ranks (``num_heads``,
    ``num_kv_heads`` and ``intermediate_size`` must be divisible by the world size). Embeddings,
    norms and the LM head stay replicated. KV caches created afterwards hold only this rank's
    heads.
    """
    rank, world = _rank_world()
    c = model.config
    for n, what in ((c.num_heads, "num_heads"), (c.num_kv_heads, "num_kv_heads"),
                    (c.intermediate_size, "intermediate_size")):
        if n % world:
            raise ValueError(f"{what} ({n}) must be divisible by the tensor-parallel size ({world})")
    for layer in model.layers:
        attn = layer.attn
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(attn, name, ColumnParallelLinear.from_linear(getattr(attn, name)))
        attn.o_proj = RowParallelLinear.from_linear(attn.o_proj)
        attn.num_heads, attn.num_kv_heads = c.num_heads // world, c.num_kv_heads // world
        mlp = layer.mlp
        if mlp.gated:
            mlp.gate_proj = ColumnParallelLinear.from_linear(mlp.gate_proj)
            mlp.up_proj = ColumnParallelLinear.from_linear(mlp.up_proj)
            mlp.down_proj = RowParallelLinear.from_linear(mlp.down_proj)
        else:
            mlp.fc = ColumnParallelLinear.from_linear(mlp.fc)
            mlp.proj = RowParallelLinear.from_linear(mlp.proj)
    model.config = dataclasses.replace(c, num_heads=c.num_heads // world, num_kv_heads=c.num_kv_heads // world,
                                       head_dim=c.head_dim, intermediate_size=c.intermediate_size // world)
    model.tensor_parallel = {"rank": rank, "world_size": world, "full_config": c}
    return model

