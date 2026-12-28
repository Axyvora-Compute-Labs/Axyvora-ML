"""Captured computation graphs: representation, optimisation passes and execution."""

from __future__ import annotations

import importlib
import math
import os
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from .. import backend as _backend
from .._tensor import OP_REGISTRY, Function
from ..tree import TreeDef
from .tracer import RANDOM_OPS, Node

__all__ = ["Sym", "Graph", "Executor", "encode_attr", "decode_attr", "encode_tree", "decode_tree",
           "resolve_function"]

IDENTITY_OPS = {"Identity", "StopGradient"}


class Sym:
    """Integer expression ``sum(coef * prod(dims))`` over named dynamic dimensions."""

    __slots__ = ("terms",)

    def __init__(self, terms: Iterable[tuple[int, Iterable[str]]]) -> None:
        merged: dict[tuple[str, ...], int] = {}
        for c, names in terms:
            key = tuple(sorted(names))
            merged[key] = merged.get(key, 0) + int(c)
        self.terms = tuple(sorted(((c, k) for k, c in merged.items() if c != 0), key=lambda t: (len(t[1]), t[1])))

    def evaluate(self, dims: dict[str, int]) -> int:
        total = 0
        for c, names in self.terms:
            v = c
            for n in names:
                v *= dims[n]
            total += v
        return int(total)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sym) and self.terms == other.terms

    def __hash__(self) -> int:
        return hash(self.terms)

    def __repr__(self) -> str:
        if not self.terms:
            return "0"
        parts = []
        for c, names in self.terms:
            if not names:
                parts.append(str(c))
            else:
                mon = "*".join(names)
                parts.append(mon if c == 1 else f"{c}*{mon}")
        return " + ".join(parts).replace("+ -", "- ")


def has_sym(v: Any) -> bool:
    if isinstance(v, Sym):
        return True
    if isinstance(v, (tuple, list)):
        return any(has_sym(x) for x in v)
    if isinstance(v, dict):
        return any(has_sym(x) for x in v.values())
    return False


def resolve(v: Any, dims: dict[str, int]) -> Any:
    if isinstance(v, Sym):
        return v.evaluate(dims)
    if isinstance(v, tuple):
        return tuple(resolve(x, dims) for x in v)
    if isinstance(v, list):
        return [resolve(x, dims) for x in v]
    if isinstance(v, dict):
        return {k: resolve(x, dims) for k, x in v.items()}
    return v


# --------------------------------------------------------------------------- #
# JSON encoding of attributes and tree structures
# --------------------------------------------------------------------------- #
def encode_attr(v: Any) -> Any:
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return {"__f__": repr(f)}
        return f
    if isinstance(v, Sym):
        return {"__sym__": [[c, list(n)] for c, n in v.terms]}
    if isinstance(v, tuple):
        return {"__tuple__": [encode_attr(x) for x in v]}
    if isinstance(v, list):
        return [encode_attr(x) for x in v]
    if isinstance(v, dict):
        return {"__dict__": {str(k): encode_attr(x) for k, x in v.items()}}
    if isinstance(v, np.dtype) or (isinstance(v, type) and issubclass(v, np.generic)):
        return {"__dtype__": np.dtype(v).name}
    if isinstance(v, _backend.Device):
        return str(v)
    raise TypeError(f"attribute value of type {type(v).__name__} cannot be exported")


def decode_attr(v: Any) -> Any:
    if isinstance(v, list):
        return [decode_attr(x) for x in v]
    if not isinstance(v, dict):
        return v
    if "__tuple__" in v:
        return tuple(decode_attr(x) for x in v["__tuple__"])
    if "__dict__" in v:
        return {k: decode_attr(x) for k, x in v["__dict__"].items()}
    if "__dtype__" in v:
        return np.dtype(v["__dtype__"])
    if "__sym__" in v:
        return Sym((c, tuple(n)) for c, n in v["__sym__"])
    if "__f__" in v:
        return float(v["__f__"])
    raise ValueError(f"cannot decode attribute {v!r}")


def encode_tree(td: TreeDef) -> Any:
    if td.kind == "*":
        return {"t": "leaf"}
    if td.kind is None:
        return {"t": "none"}
    if td.kind is list:
        return {"t": "list", "c": [encode_tree(c) for c in td.children]}
    if td.kind is dict or (isinstance(td.kind, type) and issubclass(td.kind, dict)):
        return {"t": "dict", "k": [str(k) for k in td.aux], "c": [encode_tree(c) for c in td.children]}
    if isinstance(td.kind, type) and issubclass(td.kind, tuple):
        return {"t": "tuple", "c": [encode_tree(c) for c in td.children]}
    raise TypeError(f"output container {td.kind} cannot be exported (use tuple/list/dict)")


def decode_tree(obj: Any) -> TreeDef:
    t = obj["t"]
    if t == "leaf":
        return TreeDef("*")
    if t == "none":
        return TreeDef(None)
    children = tuple(decode_tree(c) for c in obj.get("c", []))
    if t == "list":
        return TreeDef(list, None, children)
    if t == "tuple":
        return TreeDef(tuple, None, children)
    if t == "dict":
        return TreeDef(dict, tuple(obj["k"]), children)
    raise ValueError(f"unknown tree node {t!r}")


#: ops of facets that ``import axyvora`` does not load, and the module (relative to ``axyvora``) that
#: registers each. A saved model may use them, and the process that loads it has not imported that facet.
FACET_OPS = {
    "SpMM": "sparse",
    "RaggedRowReduce": "ragged", "RaggedToDense": "ragged",
    "FusedLayerNorm": "compiler.fused_ops", "FusedRMSNorm": "compiler.fused_ops",
    "FusedElementwise": "compiler.fused_ops",
}


def _may_import(module: str) -> bool:
    """Whether an op name in a model file may import ``module``: Axyvora's facets, and what the user allows."""
    parts = module.split(".")
    if parts[0] == "axyvora":
        from .._facets import FACETS

        return len(parts) > 1 and "__main__" not in parts and parts[1] in {f.name for f in FACETS}
    allowed = [m.strip() for m in os.environ.get("AXYVORA_OP_MODULES", "").split(",")]
    return any(m and (module == m or module.startswith(m + ".")) for m in allowed)


def resolve_function(op: str) -> type[Function]:
    """The primitive registered as ``op``.

    Names come from model files, and importing a module runs its code. So a name never imports anything but
    Axyvora's own facets and installed ``axyvora.ops`` plugins, unless the user listed its module in the
    ``AXYVORA_OP_MODULES`` environment variable (comma separated; a package covers its submodules).
    """
    fn = OP_REGISTRY.get(op)
    if fn is None and op in FACET_OPS:
        importlib.import_module("axyvora." + FACET_OPS[op])
        fn = OP_REGISTRY.get(op)
    cause: Optional[ImportError] = None
    home = module = op.rpartition(".")[0]  # an op written as a class is named after its module and class
    while module and fn is None:
        if _may_import(module):
            try:
                importlib.import_module(module)
            except ImportError as e:
                cause = cause or e
            fn = OP_REGISTRY.get(op)
        module = module.rpartition(".")[0]
    if fn is None:
        from .. import library

        if not library._plugins_loaded():  # custom ops shipped as `axyvora.ops` entry-point plugins
            library.load_plugins()
            fn = OP_REGISTRY.get(op)
    if fn is None:
        where = home if home and "::" not in op else "the module that defines it (with ax.library.custom_op)"
        raise KeyError(f"unknown operator {op!r}. A model file cannot import code by itself: import {where} before "
                       "loading the model, install its `axyvora.ops` plugin, or name the module in the "
                       "AXYVORA_OP_MODULES environment variable") from cause
    return fn


# --------------------------------------------------------------------------- #
# graph
# --------------------------------------------------------------------------- #
class Graph:
    """A static dataflow graph of primitive ops over numbered values."""

    def __init__(self, nodes: list[Node], inputs: list[int], outputs: list[int], constants: dict[int, Any]) -> None:
        self.nodes = nodes
        self.inputs = list(inputs)
        self.outputs = list(outputs)
        self.constants = dict(constants)
        #: ``(dtype, rank)`` per input, if known: lets compiler passes check that a rewrite is exact
        self.input_types: Optional[list[tuple[np.dtype, int]]] = None

    # -- passes ----------------------------------------------------------- #
    def eliminate_identities(self) -> "Graph":
        alias: dict[int, int] = {}
        keep = []
        for n in self.nodes:
            n.inputs = [alias.get(i, i) for i in n.inputs]
            if n.op in IDENTITY_OPS and len(n.inputs) == 1:
                alias[n.output] = n.inputs[0]
            else:
                keep.append(n)
        self.nodes = keep
        self.outputs = [alias.get(o, o) for o in self.outputs]
        return self

    def dead_code_elimination(self) -> "Graph":
        needed = set(self.outputs)
        keep = []
        for n in reversed(self.nodes):
            if n.output in needed:
                keep.append(n)
                needed.update(n.inputs)
        keep.reverse()
        self.nodes = keep
        self.constants = {k: v for k, v in self.constants.items() if k in needed}
        return self

    def optimize(self) -> "Graph":
        return self.eliminate_identities().dead_code_elimination()

    def num_values(self) -> int:
        vals = set(self.inputs) | set(self.outputs) | set(self.constants)
        for n in self.nodes:
            vals.add(n.output)
            vals.update(n.inputs)
        return (max(vals) + 1) if vals else 0

    def op_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for n in self.nodes:
            counts[n.op] = counts.get(n.op, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    def pretty(self, const_names: Optional[dict[int, str]] = None) -> str:
        const_names = const_names or {}
        lines = [f"graph(inputs={['%' + str(i) for i in self.inputs]}):"]
        for v, c in self.constants.items():
            arr = c.data if hasattr(c, "data") and not isinstance(c, np.ndarray) else c
            arr = np.asarray(arr)
            lines.append(f"  %{v} = const {arr.dtype}{list(arr.shape)}  {const_names.get(v, '')}".rstrip())
        for n in self.nodes:
            attrs = ", ".join(f"{k}={v}" for k, v in n.attrs.items())
            args = ", ".join("%" + str(i) for i in n.inputs)
            lines.append(f"  %{n.output} = {n.op}({args}{'; ' + attrs if attrs else ''})")
        lines.append(f"  return {['%' + str(o) for o in self.outputs]}")
        return "\n".join(lines)


class _NullCtx:
    """Context passed to ``forward`` during replay: attribute writes are discarded."""

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        pass

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)


NULL_CTX = _NullCtx()


class GuardFailure(Exception):
    """A guard recorded while tracing did not hold for this call (the specialisation does not apply)."""


def _guard_ok(value: Any, expected: Any) -> bool:
    value = value.get() if hasattr(value, "get") and not isinstance(value, np.ndarray) else value
    return value.shape == expected.shape and bool(np.array_equal(value, expected))


class Executor:
    """Runs a :class:`Graph` on raw arrays with liveness-based buffer freeing."""

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.n_values = graph.num_values()
        protected = set(graph.outputs) | set(graph.inputs) | set(graph.constants)
        last_use: dict[int, int] = {}
        for idx, n in enumerate(graph.nodes):
            for i in n.inputs:
                last_use[i] = idx
        frees: list[list[int]] = [[] for _ in graph.nodes]
        for v, idx in last_use.items():
            if v not in protected:
                frees[idx].append(v)
        self.plan = []
        for n, free in zip(graph.nodes, frees):
            fn = n.fn if n.fn is not None else resolve_function(n.op)
            self.plan.append((fn.forward, tuple(n.inputs), n.attrs, n.output, tuple(free), has_sym(n.attrs)))
        self.has_random = any(n.op in RANDOM_OPS for n in graph.nodes)

    def run(self, inputs: Sequence[Any], constants: dict[int, Any], dims: Optional[dict[str, int]] = None,
            profile: Optional[list] = None, guards: Optional[dict[int, Any]] = None) -> list:
        """Execute the plan. With ``profile`` (a list of ``len(plan)`` floats), add each node's seconds to it.

        ``guards`` maps value ids to the arrays they must equal (see ``ax.jit``): each is checked as
        soon as it is computed, and :class:`GuardFailure` is raised (stopping early) on a mismatch.
        """
        env: list[Any] = [None] * self.n_values
        for v, a in zip(self.graph.inputs, inputs):
            env[v] = a
        for v, a in constants.items():
            env[v] = a
        ndarray = np.ndarray
        if profile is not None:
            return self._run_profiled(env, dims, profile)
        if guards:
            for v, expected in guards.items():  # a guard on an input or constant
                if env[v] is not None and not _guard_ok(env[v], expected):
                    raise GuardFailure(v)
            for fwd, ins, attrs, out, free, sym in self.plan:
                if sym:
                    attrs = resolve(attrs, dims or {})
                r = fwd(NULL_CTX, *[env[i] for i in ins], **attrs)
                if type(r) is not ndarray:
                    r = r if hasattr(r, "__cuda_array_interface__") else np.asarray(r)
                env[out] = r
                if out in guards and not _guard_ok(r, guards[out]):
                    raise GuardFailure(out)
                for f in free:
                    env[f] = None
            return [env[o] for o in self.graph.outputs]
        for fwd, ins, attrs, out, free, sym in self.plan:
            if sym:
                attrs = resolve(attrs, dims or {})
            r = fwd(NULL_CTX, *[env[i] for i in ins], **attrs)
            if type(r) is not ndarray:
                r = r if hasattr(r, "__cuda_array_interface__") else np.asarray(r)
            env[out] = r
            for f in free:
                env[f] = None
        return [env[o] for o in self.graph.outputs]


    def _run_profiled(self, env: list, dims: Optional[dict[str, int]], profile: list) -> list:
        import time

        sync = None
        for k, (fwd, ins, attrs, out, free, sym) in enumerate(self.plan):
            if sym:
                attrs = resolve(attrs, dims or {})
            t0 = time.perf_counter()
            r = fwd(NULL_CTX, *[env[i] for i in ins], **attrs)
            if hasattr(r, "__cuda_array_interface__"):  # pragma: no cover - GPU: wait for the kernel
                if sync is None:
                    from .. import backend as _b

                    sync = _b._cupy.cuda.get_current_stream().synchronize
                sync()
            profile[k] += time.perf_counter() - t0
            if type(r) is not np.ndarray:
                r = r if hasattr(r, "__cuda_array_interface__") else np.asarray(r)
            env[out] = r
            for f in free:
                env[f] = None
        return [env[o] for o in self.graph.outputs]


def map_constants(constants: dict[int, Any], fn: Callable[[Any], Any]) -> dict[int, Any]:
    return {k: fn(v) for k, v in constants.items()}
