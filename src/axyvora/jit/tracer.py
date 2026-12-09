"""Graph capture: an op observer that records every primitive call.

While a :class:`Tracer` is installed as the thread's observer, every
``Function.apply`` reports ``(op, inputs, attrs, output)``.  Tensors that were
not produced by a recorded op (and are not inputs) become *captured
constants* (module parameters, Python scalars wrapped as tensors, ...).

The tracer also enforces the rules that make replay correct, raising clear
errors instead of silently producing wrong graphs:

* converting a value that depends on the inputs to Python (``bool(x)``,
  ``x.item()``, ``x.numpy()``) -> :class:`ConcretizationError` (data-dependent
  Python control flow cannot be captured);
* in-place updates / ``.backward()`` / ``optimizer.step()`` -> :class:`TracingError`
  (side effects are not replayed; use the functional APIs instead).
"""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

from .._state import STATE
from .._tensor import Tensor

__all__ = ["Tracer", "TracingError", "ConcretizationError", "Node", "trace_scope", "scope_stack"]

_SCOPES = threading.local()


def scope_stack() -> list:
    """This thread's stack of module paths: recorded as ``Node.scope`` (used by ``export``)."""
    stack = getattr(_SCOPES, "stack", None)
    if stack is None:
        stack = _SCOPES.stack = []
    return stack

RANDOM_OPS = {
    "RandomUniform", "RandomNormal", "RandomNormalLike", "RandomInt", "RandomBernoulliLike", "RandomDropoutMask",
    "RandomPermutation",
}


class TracingError(RuntimeError):
    """An operation that cannot be captured in a graph was used during tracing."""


class ConcretizationError(TracingError):
    """A traced (input-dependent) value was converted to a concrete Python value."""


class Node:
    """One recorded op. ``scope`` is the dotted path of the module that ran it (``""`` if unknown)."""

    __slots__ = ("op", "fn", "inputs", "attrs", "output", "scope")

    def __init__(self, op: str, fn: Any, inputs: list[int], attrs: dict, output: int, scope: str = "") -> None:
        self.op, self.fn, self.inputs, self.attrs, self.output = op, fn, inputs, attrs, output
        self.scope = scope

    def __repr__(self) -> str:
        return f"%{self.output} = {self.op}({', '.join('%' + str(i) for i in self.inputs)}; {self.attrs})"


class Tracer:
    records_ops = True  # every op (including backward ops) must go through Function.apply

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.vid: dict[int, int] = {}
        self.keep: list[Tensor] = []  # keep traced tensors alive so ids stay unique
        self.constants: dict[int, Tensor] = {}
        self.inputs: list[int] = []
        self.traced: set[int] = set()
        self._next = 0
        #: with ``allow_guards`` a traced value read by Python (``bool()``, ``.item()``, ...) is
        #: recorded as a guard ``(value id, concrete array)`` instead of raising: the graph is then a
        #: specialisation that is valid only while every guard value repeats (see ``ax.jit``).
        self.allow_guards = False
        self.guards: list[tuple[int, Any]] = []

    # -- value bookkeeping -------------------------------------------------- #
    def _new(self, t: Tensor) -> int:
        v = self._next
        self._next += 1
        self.vid[id(t)] = v
        self.keep.append(t)
        return v

    def add_input(self, t: Tensor) -> int:
        v = self._new(t)
        self.inputs.append(v)
        self.traced.add(v)
        return v

    def lookup(self, t: Tensor) -> int:
        v = self.vid.get(id(t))
        if v is None:
            v = self._new(t)
            self.constants[v] = t
        return v

    def is_traced(self, t: Tensor) -> bool:
        v = self.vid.get(id(t))
        return v is not None and v in self.traced

    # -- observer protocol (called by Function.apply & friends) ------------ #
    def begin(self, fn: Any) -> None:
        return None

    def end(self, fn: Any, inputs: tuple, attrs: dict, out: Tensor, token: Any) -> None:
        in_ids = [self.lookup(t) for t in inputs]
        v = self._new(out)
        if fn.op_name in RANDOM_OPS or any(i in self.traced for i in in_ids):
            self.traced.add(v)
        stack = getattr(_SCOPES, "stack", None)
        self.nodes.append(Node(fn.op_name, fn, in_ids, attrs, v, stack[-1] if stack else ""))

    def concretize(self, t: Tensor) -> None:
        if self.is_traced(t) and self.allow_guards:
            v = self.vid[id(t)]
            if not any(g == v for g, _ in self.guards):
                self.guards.append((v, np.array(t.data, copy=True)))
            return
        if self.is_traced(t):
            raise ConcretizationError(
                "a value that depends on the function's inputs was converted to a Python value "
                "(bool()/float()/int()/.item()/.numpy()) while tracing. Data-dependent Python control "
                "flow cannot be compiled: use ax.where(...) for selections, or keep the logic outside the "
                "compiled function."
            )

    def inplace(self, t: Tensor) -> None:
        raise TracingError(
            "in-place modification of a tensor inside a traced function is not supported because side "
            "effects are not replayed. Use out-of-place ops or `x = x.at[idx].set(v)`. (BatchNorm in "
            "training mode updates running statistics in place: trace/export models in eval() mode.)"
        )

    def stateful_backward(self) -> None:
        raise TracingError(
            "`.backward()` cannot be used inside a jit-compiled function; compute gradients functionally "
            "with ax.grad / ax.value_and_grad instead."
        )

    def side_effect(self, what: str) -> None:
        raise TracingError(f"{what} has side effects that cannot be traced; use axyvora.optim.functional "
                           "inside compiled functions.")


class trace_scope:
    """Install ``tracer`` as the current thread's observer for the ``with`` block."""

    def __init__(self, tracer: Optional[Tracer]) -> None:
        self.tracer = tracer
        self._prev: Any = None

    def __enter__(self) -> Optional[Tracer]:
        self._prev = STATE.observer
        STATE.observer = self.tracer
        return self.tracer

    def __exit__(self, *exc: object) -> None:
        STATE.observer = self._prev
