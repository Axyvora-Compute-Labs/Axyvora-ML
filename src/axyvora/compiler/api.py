"""``ax.compile``: trace, optimise and execute a model as one inference graph."""

from __future__ import annotations

import time
from typing import Any, Optional, Sequence

import numpy as np

from .._tensor import Tensor, _make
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
    g, report = optimize_graph(g, passes)
    prog.graph = g
    return report


class CompiledModel:
    """A model traced to an optimised graph per input signature (inference only, no autograd).

    Use :func:`compile` to create one. Calling it returns tensors with the same
    structure as the model's output. ``report`` describes what the passes did;
    :meth:`profile` times every op.
    """

    def __init__(self, model: Any, passes: Sequence[str], dynamic_batch: bool, max_cache_size: int) -> None:
        self.model = model
        self.passes = tuple(passes)
        self.dynamic_batch = dynamic_batch
        self.max_cache_size = max_cache_size
        self._cache: dict[tuple, tuple] = {}
        self.report: dict = {}

    def _key(self, arrays: list[np.ndarray]) -> tuple:
        if self.dynamic_batch:
            return tuple((a.dtype.str, a.shape[1:] if a.ndim else ()) for a in arrays)
        return tuple((a.dtype.str, a.shape) for a in arrays)

    def _entry(self, arrays: list[np.ndarray]) -> tuple:
        key = self._key(arrays)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        from ..deploy import export

        prog = export(self.model, tuple(_make(a) for a in arrays),
                      dynamic_batch=self.dynamic_batch and all(a.ndim for a in arrays))
        consts = {k: np.asarray(v) for k, v in prog.graph.constants.items()}
        g = Graph(prog.graph.nodes, prog.graph.inputs, prog.graph.outputs, consts)
        g, self.report = optimize_graph(g, self.passes)
        dims_of = [{ax: s for ax, s in enumerate(spec.shape) if isinstance(s, str)} for spec in prog.inputs]
        entry = (g, Executor(g), prog.out_tree, dims_of)
        if len(self._cache) >= self.max_cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = entry
        return entry

    @staticmethod
    def _arrays(args: Sequence[Any]) -> list[np.ndarray]:
        return [a.data if isinstance(a, Tensor) else np.asarray(a) for a in args]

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
            max_cache_size: int = 16, autotune: Any = None) -> Any:
    """Compile ``model`` (an ``nn.Module`` in eval mode, or a function of tensors) for fast inference.

    The model is traced on the first call for each input signature (with a
    dynamic batch dimension by default, so batch sizes share one graph), the graph
    is optimised (common subexpressions, BatchNorm/affine folding into
    convolutions and linear layers, LayerNorm/RMSNorm and attention fusion,
    element-wise fusion — see :mod:`axyvora.compiler.passes`) and executed
    without autograd bookkeeping. For compiled *training* steps use :func:`axyvora.jit`.

    ``autotune=example_inputs`` (a tensor or tuple) measures candidate pass pipelines and
    kernel parameters on those inputs and returns the fastest as a
    :class:`~axyvora.compiler.autotune.TunedModel` (see :func:`axyvora.compiler.autotune`).
    """
    if autotune is not None:
        from .autotune import autotune as _autotune

        examples = autotune if isinstance(autotune, tuple) else (autotune,)
        return _autotune(model, *examples, dynamic_batch=dynamic_batch)
    unknown = [p for p in passes if p not in PASSES]
    if unknown:
        raise ValueError(f"unknown compiler passes {unknown}")
    return CompiledModel(model, passes, dynamic_batch, max_cache_size)
