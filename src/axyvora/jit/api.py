"""``ax.jit``: trace once per input signature, then replay the captured graph."""

from __future__ import annotations

import functools
import warnings
from collections import OrderedDict
from typing import Any, Callable, NamedTuple, Optional, Sequence, Union

import numpy as np

from .._state import STATE, is_grad_enabled, no_grad
from .._tensor import Tensor, _make
from ..tree import tree_flatten, tree_unflatten
from .graph import Executor, Graph
from .tracer import Tracer, trace_scope

__all__ = ["jit", "CompiledFunction", "trace", "TraceResult"]


def _hashable(v: Any) -> Any:
    try:
        hash(v)
        return v
    except TypeError:
        return ("__id__", id(v))


def _owner_module(fun: Any) -> Any:
    from ..nn.modules.module import Module

    if isinstance(fun, Module):
        return fun
    owner = getattr(fun, "__self__", None)
    return owner if isinstance(owner, Module) else None


class _Entry:
    __slots__ = ("executor", "constants", "out_def", "statics", "n_out", "graph")

    def __init__(self, graph: Graph, out_def: Any, statics: dict[int, Any], n_out: int) -> None:
        self.graph = graph
        self.executor = Executor(graph)
        self.constants = graph.constants  # vid -> live Tensor (read at every call)
        self.out_def = out_def
        self.statics = statics
        self.n_out = n_out

    def grad_constants(self) -> bool:
        return any(t.requires_grad for t in self.constants.values())

    def run(self, arrays: list) -> Any:
        consts = {v: t.data for v, t in self.constants.items()}
        results = iter(self.executor.run(arrays, consts))
        leaves = []
        for j in range(self.n_out):
            leaves.append(self.statics[j] if j in self.statics else _make(next(results)))
        return tree_unflatten(self.out_def, leaves)


class TraceResult(NamedTuple):
    graph: Graph
    out_def: Any
    statics: dict
    n_out: int
    out_tensors: list
    tracer: Tracer


def trace(fun: Callable[..., Any], *args: Any, **kwargs: Any) -> TraceResult:
    """Trace ``fun`` on example arguments into a :class:`Graph` (not yet optimised).

    Tensor/ndarray leaves of the arguments become graph inputs (in flattening order).
    """
    leaves, treedef = tree_flatten((args, kwargs))
    tracer = Tracer()
    new_leaves = list(leaves)
    for i, leaf in enumerate(leaves):
        if isinstance(leaf, (Tensor, np.ndarray)):
            t = _make(leaf.data if isinstance(leaf, Tensor) else np.asarray(leaf))
            tracer.add_input(t)
            new_leaves[i] = t
    a2, k2 = tree_unflatten(treedef, new_leaves)
    with trace_scope(tracer), no_grad():
        out = fun(*a2, **k2)
    out_leaves, out_def = tree_flatten(out)
    out_vids, statics = [], {}
    for j, o in enumerate(out_leaves):
        if isinstance(o, Tensor):
            out_vids.append(tracer.lookup(o))
        else:
            statics[j] = o
    graph = Graph(tracer.nodes, tracer.inputs, out_vids, tracer.constants)
    out_tensors = [o for o in out_leaves if isinstance(o, Tensor)]
    return TraceResult(graph, out_def, statics, len(out_leaves), out_tensors, tracer)


class CompiledFunction:
    """Callable produced by :func:`jit`. Caches one graph per input signature."""

    def __init__(self, fun: Callable[..., Any], static_argnums: Sequence[int] = (), max_cache_size: int = 64) -> None:
        self._fun = fun
        self._static = tuple(static_argnums)
        self._cache: "OrderedDict[Any, _Entry]" = OrderedDict()
        self.max_cache_size = max(1, int(max_cache_size))
        self._warned = False
        functools.update_wrapper(self, fun, updated=())

    def _split(self, args: tuple) -> tuple[tuple, tuple]:
        static = tuple(_hashable(args[i]) for i in self._static if i < len(args))
        dyn = tuple(None if i in self._static else a for i, a in enumerate(args))
        return static, dyn

    def _mode_key(self) -> Any:
        mod = _owner_module(self._fun)
        if mod is None:
            return None
        return tuple(m.training for m in mod.modules())

    def _signature(self, args: tuple, kwargs: dict) -> tuple:
        static, dyn = self._split(args)
        leaves, treedef = tree_flatten((dyn, kwargs))
        parts = []
        for leaf in leaves:
            if isinstance(leaf, (Tensor, np.ndarray)):
                parts.append(("T", tuple(leaf.shape), str(leaf.dtype)))
            else:
                parts.append(("S", _hashable(leaf)))
        return (treedef, tuple(parts), static, self._mode_key()), leaves

    def get_graph(self, *args: Any, **kwargs: Any) -> Graph:
        """Return the (optimised) graph that would run for these arguments."""
        key, _ = self._signature(args, kwargs)
        entry = self._cache.get(key) or self._compile(key, args, kwargs)
        return entry.graph

    def _compile(self, key: Any, args: tuple, kwargs: dict) -> _Entry:
        static_vals = {i: args[i] for i in self._static if i < len(args)}

        def call(*dyn_args: Any, **kw: Any) -> Any:
            full = [static_vals.get(i, a) for i, a in enumerate(dyn_args)]
            return self._fun(*full, **kw)

        _, dyn = self._split(args)
        graph, out_def, statics, n_out = trace(call, *dyn, **kwargs)[:4]
        graph.optimize()
        entry = _Entry(graph, out_def, statics, n_out)
        self._cache[key] = entry
        while len(self._cache) > self.max_cache_size:  # LRU eviction (e.g. many distinct input shapes)
            self._cache.popitem(last=False)
        return entry

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if STATE.observer is not None:  # nested in another trace / profiler: run inline
            return self._fun(*args, **kwargs)
        key, leaves = self._signature(args, kwargs)
        grad_on = is_grad_enabled()
        if grad_on and any(isinstance(leaf, Tensor) and leaf.requires_grad for leaf in leaves):
            return self._fun(*args, **kwargs)  # caller wants autograd through this call
        entry = self._cache.get(key)
        if entry is None:
            entry = self._compile(key, args, kwargs)
        else:
            self._cache.move_to_end(key)
        if grad_on and entry.grad_constants():
            if not self._warned:
                warnings.warn(
                    "ax.jit: captured parameters require grad and grad mode is enabled, so the call runs "
                    "eagerly to keep autograd working. For compiled inference wrap calls in "
                    "`with ax.no_grad():`; for compiled training pass parameters as explicit arguments "
                    "and use ax.value_and_grad.", RuntimeWarning, stacklevel=2)
                self._warned = True
            return self._fun(*args, **kwargs)
        arrays = [leaf.data if isinstance(leaf, Tensor) else np.asarray(leaf)
                  for leaf in leaves if isinstance(leaf, (Tensor, np.ndarray))]
        return entry.run(arrays)

    def clear_cache(self) -> None:
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        return len(self._cache)


def jit(fun: Optional[Callable[..., Any]] = None, *, static_argnums: Union[int, Sequence[int]] = (),
        max_cache_size: int = 64) -> Any:
    """Compile ``fun`` by tracing it into a graph of primitive ops.

    The first call for a given input *signature* (pytree structure, tensor
    shapes/dtypes and non-tensor values) traces ``fun``; later calls replay the
    captured graph without Python-level model code or autograd bookkeeping.

    Rules (enforced with clear errors): no data-dependent Python control flow
    on traced values, and no in-place side effects.  Parameters captured from
    closures/modules are read live on every call, so weight updates are seen.

    Can be used as ``@ax.jit`` or ``ax.jit(fn, static_argnums=(1,))``.  At most
    ``max_cache_size`` compiled signatures are kept (least recently used are evicted).
    """
    nums = (static_argnums,) if isinstance(static_argnums, int) else tuple(static_argnums)
    if fun is None:
        return lambda f: CompiledFunction(f, nums, max_cache_size)
    return CompiledFunction(fun, nums, max_cache_size)
