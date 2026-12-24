"""``ax.compile``: trace, optimise and execute a model as one inference graph."""

from __future__ import annotations

import threading
import time
from typing import Any, Optional, Sequence

import numpy as np

from .._tensor import _make, _to_array
from ..deploy import ExportError, export
from ..jit.graph import Executor, Graph
from ..tree import tree_unflatten
from .passes import DEFAULT_PASSES, PASSES, optimize_graph

__all__ = ["compile", "CompiledModel", "ExecutionProfile", "optimize_program"]


class ExecutionProfile:
    """Per-op execution time of a graph, aggregated over ``runs`` executions."""

    def __init__(self, graph: Graph, seconds: list[float], runs: int) -> None:
        self.runs = runs
        self.by_node = [(n.op, s / runs) for n, s in zip(graph.nodes, seconds)]
        totals: dict[str, list] = {}
        for op, s in self.by_node:
            t = totals.setdefault(op, [0.0, 0])
            t[0] += s
            t[1] += 1
        self.by_op = dict(sorted(((k, (v[0], v[1])) for k, v in totals.items()), key=lambda kv: -kv[1][0]))
        self.total = sum(s for _, s in self.by_node)

    def table(self, top: int = 15) -> str:
        lines = [f"{'op':<20}{'calls':>6}{'ms/run':>10}{'%':>7}"]
        for op, (secs, calls) in list(self.by_op.items())[:top]:
            pct = 100 * secs / self.total if self.total else 0.0
            lines.append(f"{op:<20}{calls:>6}{secs * 1e3:>10.3f}{pct:>7.1f}")
        lines.append(f"{'total':<20}{len(self.by_node):>6}{self.total * 1e3:>10.3f}{100.0:>7.1f}")
        return "\n".join(lines)

    __str__ = table


def optimize_program(prog: Any, passes: Sequence[str] = DEFAULT_PASSES) -> dict:
    """Optimise an :class:`~axyvora.deploy.ExportedProgram`'s graph in place; returns the pass report."""
    g = Graph(prog.graph.nodes, prog.graph.inputs, prog.graph.outputs,
              {k: np.asarray(v) for k, v in prog.graph.constants.items()})
    g.input_types = [(s.dtype, len(s.shape)) for s in prog.inputs]
    g, report = optimize_graph(g, passes)
    prog.graph = g
    return report


class CompiledModel:
    """A model traced to an optimised graph per input signature (inference only, no autograd).

    Use :func:`compile` to create one. Calling it returns tensors with the same
    structure as the model's output. ``report`` describes what the passes did;
    :meth:`profile` times every op.
    """

    def __init__(self, model: Any, passes: Sequence[str], dynamic_batch: bool, max_cache_size: int,
                 executor: str = "interpreter", schedule: Optional[str] = None) -> None:
        self.model = model
        self.passes = tuple(passes)
        self.dynamic_batch = dynamic_batch
        self.max_cache_size = max_cache_size
        self.executor = executor
        self.schedule = schedule
        self._cache: dict[tuple, tuple] = {}
        self._fixed: set[tuple] = set()  # dynamic keys whose graph depends on the batch size
        self._lock = threading.RLock()
        self.report: dict = {}

    def __getstate__(self) -> dict:  # a copy traces its own model
        return {k: v for k, v in self.__dict__.items() if k not in ("_cache", "_fixed", "_lock")}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state, _cache={}, _fixed=set(), _lock=threading.RLock())

    def _key(self, arrays: list[np.ndarray]) -> tuple[tuple, bool]:
        """The cache key of a call, and whether its graph takes any batch size."""
        if self.dynamic_batch and len({a.shape[:1] for a in arrays}) <= 1 and all(a.ndim for a in arrays):
            key = tuple((a.dtype.str, a.shape[1:]) for a in arrays)
            if key not in self._fixed:
                return key, True
        return tuple((a.dtype.str, a.shape) for a in arrays), False

    def _entry(self, arrays: list[np.ndarray]) -> tuple:
        key = self._key(arrays)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        with self._lock:  # one thread traces, the others wait for its graph
            key = self._key(arrays)
            entry = self._cache.get(key)
            if entry is None:
                try:
                    entry = self._compile(arrays, key[1])
                except ExportError:
                    if not key[1]:
                        raise
                    # the model does something else at another batch size, or axis 0 is no batch axis at all: one
                    # graph per shape is still right
                    self._fixed.add(key[0])
                    return self._entry(arrays)
                if len(self._cache) >= self.max_cache_size:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = entry
            return entry

    def _compile(self, arrays: list[np.ndarray], dynamic: bool) -> tuple:
        prog = export(self.model, tuple(_make(a) for a in arrays), dynamic_batch=dynamic)
        consts = {k: np.asarray(v) for k, v in prog.graph.constants.items()}
        g = Graph(prog.graph.nodes, prog.graph.inputs, prog.graph.outputs, consts)
        g.input_types = [(a.dtype, a.ndim) for a in arrays]
        g, self.report = optimize_graph(g, self.passes)
        dims_of = [{ax: s for ax, s in enumerate(spec.shape) if isinstance(s, str)} for spec in prog.inputs]
        if self.schedule == "memory":
            from .schedule import schedule_for_memory

            dims = {name: a.shape[ax] for a, d in zip(arrays, dims_of) for ax, name in d.items()}
            g, self.report["schedule"] = schedule_for_memory(g, *arrays, dims=dims)
        if self.executor == "codegen":
            from .pyexec import CodegenExecutor

            ex: Any = CodegenExecutor(g)
        else:
            ex = Executor(g)
        return g, ex, prog.out_tree, dims_of

    @staticmethod
    def _arrays(args: Sequence[Any]) -> list[np.ndarray]:
        return [_to_array(a) for a in args]

    def _run(self, args: Sequence[Any], profile: Optional[list] = None, entry: Optional[tuple] = None) -> Any:
        arrays = self._arrays(args)
        g, ex, out_tree, dims_of = entry or self._entry(arrays)
        dims = {name: a.shape[ax] for a, d in zip(arrays, dims_of) for ax, name in d.items()}
        outs = ex.run(arrays, g.constants, dims, profile=profile)
        return tree_unflatten(out_tree, [_make(o) for o in outs])

    def __call__(self, *args: Any) -> Any:
        return self._run(args)

    def graph_for(self, *args: Any) -> Graph:
        """The optimised graph used for inputs like ``args``."""
        return self._entry(self._arrays(args))[0]

    def memory_plan(self, *args: Any) -> Any:
        """Liveness and static arena plan of the graph for ``args`` (see :mod:`axyvora.compiler.schedule`)."""
        from .schedule import plan_memory

        arrays = self._arrays(args)
        g, _, _, dims_of = self._entry(arrays)
        dims = {name: a.shape[ax] for a, d in zip(arrays, dims_of) for ax, name in d.items()}
        return plan_memory(g, *arrays, dims=dims)

    def profile(self, *args: Any, runs: int = 10, warmup: int = 2) -> ExecutionProfile:
        """Time every op of the optimised graph on ``args`` (averaged over ``runs``)."""
        entry = self._entry(self._arrays(args))
        for _ in range(warmup):
            self._run(args, entry=entry)
        seconds = [0.0] * len(entry[1].plan)
        t0 = time.perf_counter()
        for _ in range(runs):
            self._run(args, profile=seconds, entry=entry)
        prof = ExecutionProfile(entry[0], seconds, runs)
        prof.wall = (time.perf_counter() - t0) / runs
        return prof


def compile(model: Any, *, passes: Sequence[str] = DEFAULT_PASSES, dynamic_batch: bool = True,  # noqa: A001
            max_cache_size: int = 16, autotune: Any = None, executor: str = "interpreter",
            schedule: Optional[str] = None) -> Any:
    """Compile ``model`` (an ``nn.Module`` in eval mode, or a function of tensors) for fast inference.

    The model is traced on the first call for each input signature (with a dynamic batch
    dimension by default, so batch sizes share one graph; a model whose graph depends on the
    batch size gets one per shape), the graph is optimised (common subexpressions,
    BatchNorm/affine folding into convolutions and linear layers, LayerNorm/RMSNorm and
    attention fusion, element-wise fusion — see :mod:`axyvora.compiler.passes`) and executed
    without autograd bookkeeping. A compiled model may be called from several threads. For
    compiled *training* steps use :func:`axyvora.jit`.

    ``autotune=example_inputs`` (a tensor or tuple) measures candidate pass pipelines and
    kernel parameters on those inputs and returns the fastest as a
    :class:`~axyvora.compiler.autotune.TunedModel` (see :func:`axyvora.compiler.autotune`).

    ``executor="codegen"`` runs each graph through generated straight-line Python
    (:class:`~axyvora.compiler.pyexec.CodegenExecutor`) instead of the plan interpreter: same
    ops and results, less per-op overhead, which helps small inputs (about 8% at batch 1 on a
    small MLP; nothing measurable once ops are large).

    ``schedule="memory"`` reorders each graph's ops to lower the peak of live intermediates
    (:func:`~axyvora.compiler.schedule.schedule_for_memory`); results are unchanged and
    ``report["schedule"]`` shows the simulated peak before and after. :meth:`CompiledModel.memory_plan`
    reports liveness and a static arena layout.
    """
    if autotune is not None:
        from .autotune import autotune as _autotune

        examples = autotune if isinstance(autotune, tuple) else (autotune,)
        return _autotune(model, *examples, dynamic_batch=dynamic_batch)
    unknown = [p for p in passes if p not in PASSES]
    if unknown:
        raise ValueError(f"unknown compiler passes {unknown}")
    if executor not in ("interpreter", "codegen"):
        raise ValueError(f"executor must be 'interpreter' or 'codegen', got {executor!r}")
    if schedule not in (None, "memory"):
        raise ValueError(f"schedule must be None or 'memory', got {schedule!r}")
    return CompiledModel(model, passes, dynamic_batch, max_cache_size, executor, schedule)
