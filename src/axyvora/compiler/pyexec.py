"""Straight-line Python execution of a graph (``ax.compile(..., executor="codegen")``).

:class:`~axyvora.jit.graph.Executor` *interprets* a plan: for every node it builds the argument
list from an environment list, calls the op, checks the result type and frees dead values.
:class:`CodegenExecutor` generates one Python function per graph instead, with every op call
written out::

    def _run(v0, _dims):
        v3 = F0(NULL, v0, c1, c2)
        if v3.__class__ is not ndarray: v3 = _fix(v3)
        v4 = F1(NULL, v3, **A1)
        ...
        del v3
        return [v11]

The ops, their order and the moment each intermediate is released are exactly those of the
interpreter, so results are bit-identical; what goes away is per-node interpreter work. That
matters when ops are small (batch-1 inference of small models). Measured on a 5-node MLP
(256-512-512-10, Apple M2, NumPy 2.5): 71 µs instead of 77 µs per call at batch 1, 343 µs
instead of 351 µs at batch 32. Large ops see no difference.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ..jit.graph import NULL_CTX, Executor, Graph, has_sym, resolve, resolve_function

__all__ = ["CodegenExecutor"]


def _fix(r: Any) -> Any:
    return r if hasattr(r, "__cuda_array_interface__") else np.asarray(r)


class CodegenExecutor:
    """Runs a :class:`~axyvora.jit.graph.Graph` through generated straight-line Python.

    Drop-in for :class:`~axyvora.jit.graph.Executor` (same ``run`` signature and ``plan``);
    profiling and guarded runs are delegated to an interpreter, so per-op timings stay available.
    ``source`` holds the generated code.
    """

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self._interp: Optional[Executor] = None
        self._consts_ref: Any = None
        self._ns: dict = {"NULL": NULL_CTX, "ndarray": np.ndarray, "_fix": _fix, "_resolve": resolve}
        self._const_names = {v: f"c{v}" for v in graph.constants}
        self.source = self._generate()
        exec(compile(self.source, f"<axyvora-codegen-{id(self):x}>", "exec"), self._ns)  # noqa: S102 - our own code
        self._fn = self._ns["_run"]

    def _name(self, v: int) -> str:
        return self._const_names.get(v) or f"v{v}"

    def _generate(self) -> str:
        g = self.graph
        last_use: dict[int, int] = {}
        for k, n in enumerate(g.nodes):
            for i in n.inputs:
                last_use[i] = k
        protected = set(g.outputs) | set(g.inputs) | set(g.constants)
        params = [f"v{i}" for i in g.inputs]
        lines = [f"def _run({', '.join(params + ['_dims'])}):"]
        for k, n in enumerate(g.nodes):
            fn = n.fn if n.fn is not None else resolve_function(n.op)
            self._ns[f"F{k}"] = fn.forward
            args = ", ".join(["NULL"] + [self._name(i) for i in n.inputs])
            if n.attrs:
                self._ns[f"A{k}"] = n.attrs
                kw = f", **_resolve(A{k}, _dims or {{}})" if has_sym(n.attrs) else f", **A{k}"
            else:
                kw = ""
            out = f"v{n.output}"
            lines.append(f"    {out} = F{k}({args}{kw})  # {n.op}")
            lines.append(f"    if {out}.__class__ is not ndarray: {out} = _fix({out})")
            dead = sorted({i for i in n.inputs if last_use.get(i) == k and i not in protected})
            if dead:
                lines.append("    del " + ", ".join(f"v{i}" for i in dead))
        lines.append(f"    return [{', '.join(self._name(o) for o in g.outputs)}]")
        return "\n".join(lines) + "\n"

    def _interpreter(self) -> Executor:
        if self._interp is None:
            self._interp = Executor(self.graph)
        return self._interp

    @property
    def plan(self) -> list:
        return self._interpreter().plan

    def run(self, inputs: Sequence[Any], constants: dict[int, Any], dims: Optional[dict[str, int]] = None,
            profile: Optional[list] = None, guards: Optional[dict[int, Any]] = None) -> list:
        """Execute the graph; same contract as :meth:`axyvora.jit.graph.Executor.run`."""
        if profile is not None or guards:
            return self._interpreter().run(inputs, constants, dims, profile=profile, guards=guards)
        if constants is not self._consts_ref:  # bind the constant arrays as globals of the generated code
            for v, name in self._const_names.items():
                c = constants[v]
                self._ns[name] = c.data if hasattr(c, "data") and not isinstance(c, np.ndarray) and \
                    not hasattr(c, "__cuda_array_interface__") else c
            self._consts_ref = constants
        return self._fn(*inputs, dims)
