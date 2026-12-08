"""Memory-aware scheduling and static memory planning for inference graphs.

Intermediate tensors of a graph are alive from the op that makes them to the last op that reads
them. The executors free each one right after its last use, so the order of the ops decides how
many are alive at once:

* :func:`plan_memory` measures every value once on example inputs (shape, bytes, whether it is a
  view of another value) and simulates the executor's liveness. It reports the peak of live
  intermediate bytes, where it happens, and a static arena layout: an offset for each tensor so
  that tensors alive at the same time never overlap, placed greedily by size. The arena size is
  what a runtime with one preallocated buffer would need (``firmware`` uses the same idea).
* :func:`schedule_for_memory` reorders the ops to lower that peak. It schedules greedily by
  freed-minus-allocated bytes and keeps the new order only if its simulated peak is lower. Graphs
  with random ops are left alone. ``ax.compile(model, schedule="memory")`` applies it.

The ops and their inputs are unchanged, so results are identical; only the order and the moment
memory is released change. Views (``reshape``, slices) share their base's memory, so they add no
bytes and keep the base alive until they are last used.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ..jit.graph import NULL_CTX, Graph, has_sym, resolve, resolve_function
from ..jit.tracer import RANDOM_OPS

__all__ = ["ValueInfo", "MemoryPlan", "measure_values", "plan_memory", "schedule_for_memory"]


class ValueInfo:
    """Shape, dtype and size of one graph value; ``alias_of`` names the value whose memory it views."""

    __slots__ = ("shape", "dtype", "nbytes", "alias_of")

    def __init__(self, shape: tuple, dtype: Any, nbytes: int, alias_of: Optional[int]) -> None:
        self.shape, self.dtype, self.nbytes, self.alias_of = shape, dtype, nbytes, alias_of

    def __repr__(self) -> str:
        view = f", view of %{self.alias_of}" if self.alias_of is not None else ""
        return f"ValueInfo({self.dtype}{list(self.shape)}, {self.nbytes} B{view})"


def _root(a: Any) -> Any:
    while getattr(a, "base", None) is not None and isinstance(a.base, np.ndarray):
        a = a.base
    return a


def measure_values(graph: Graph, *inputs: Any, dims: Optional[dict] = None) -> dict:
    """Run ``graph`` once on ``inputs`` and describe every value it produces (``{id: ValueInfo}``).

    All intermediates are kept alive during this one run, to tell views from fresh buffers.
    """
    env: dict = {}
    for v, a in zip(graph.inputs, inputs):
        env[v] = a.data if hasattr(a, "data") and not isinstance(a, np.ndarray) else np.asarray(a)
    for v, c in graph.constants.items():
        env[v] = c.data if hasattr(c, "data") and not isinstance(c, np.ndarray) else c
    owner_of_root: dict = {id(_root(a)): v for v, a in env.items() if isinstance(a, np.ndarray)}
    keep = list(env.values())
    info: dict = {}
    for n in graph.nodes:
        fn = n.fn if n.fn is not None else resolve_function(n.op)
        attrs = resolve(n.attrs, dims or {}) if has_sym(n.attrs) else n.attrs
        r = fn.forward(NULL_CTX, *[env[i] for i in n.inputs], **attrs)
        r = r if isinstance(r, np.ndarray) or hasattr(r, "__cuda_array_interface__") else np.asarray(r)
        env[n.output] = r
        keep.append(r)
        root = _root(r)
        owner = owner_of_root.get(id(root))
        if owner is not None and root is not r:
            info[n.output] = ValueInfo(tuple(r.shape), r.dtype, 0, owner)
        else:
            owner_of_root[id(root)] = n.output
            info[n.output] = ValueInfo(tuple(r.shape), r.dtype, int(r.nbytes), None)
    return info


class MemoryPlan:
    """Liveness of a graph's intermediates in one execution order, and a static arena layout.

    ``peak_bytes`` is the most intermediate memory alive at once. ``arena_bytes`` is the size of a
    single buffer that holds every intermediate at its ``offsets[value]``, and it is never
    below the peak. ``total_bytes`` is what the intermediates would need without any reuse.
    ``live_bytes[k]`` is what is alive while step ``k`` runs. Graph inputs are the caller's and are
    not counted. Constants (weights) are reported as ``weight_bytes``.
    """

    def __init__(self, graph: Graph, info: dict, order: list) -> None:
        self.order = order  # node outputs, in execution order
        nodes = {n.output: n for n in graph.nodes}
        outputs = set(graph.outputs)
        step_of = {out: k for k, out in enumerate(order)}

        def owner(v: int) -> int:
            seen = 0
            while v in info and info[v].alias_of is not None and seen < len(info) + 1:
                v = info[v].alias_of
                seen += 1
            return v

        last = {}
        end = len(order)
        for k, out in enumerate(order):
            for i in nodes[out].inputs:
                o = owner(i)
                last[o] = max(last.get(o, -1), k)
        for o in outputs:
            last[owner(o)] = end  # outputs (and what they view) live to the end
        self.intervals: dict = {}
        for out in order:
            vi = info[out]
            if vi.alias_of is None:
                self.intervals[out] = (step_of[out], last.get(out, step_of[out]), vi.nbytes)
        alive = 0
        self.live_bytes: list = []
        frees: dict = {}
        for v, (_start, stop, _size) in self.intervals.items():
            frees.setdefault(stop, []).append(v)
        for k, out in enumerate(order):
            if out in self.intervals:
                alive += self.intervals[out][2]
            self.live_bytes.append(alive)
            for v in frees.get(k, ()):
                if v not in outputs:
                    alive -= self.intervals[v][2]
        self.peak_bytes = max(self.live_bytes, default=0)
        self.peak_step = int(np.argmax(self.live_bytes)) if self.live_bytes else 0
        self.peak_op = nodes[order[self.peak_step]].op if order else ""
        self.total_bytes = sum(size for _, _, size in self.intervals.values())
        self.offsets = _arena(self.intervals)
        self.arena_bytes = max((self.offsets[v] + s for v, (_, _, s) in self.intervals.items()), default=0)
        self.weight_bytes = sum(int(np.asarray(graph.constants[v]).nbytes) for v in graph.constants)
        self.n_values = len(self.intervals)

    def table(self) -> str:
        mb = 1 / 2 ** 20
        return "\n".join([
            f"intermediates     {self.n_values:>8} tensors",
            f"without reuse     {self.total_bytes * mb:>10.2f} MiB",
            f"peak live         {self.peak_bytes * mb:>10.2f} MiB   (step {self.peak_step}, {self.peak_op})",
            f"static arena      {self.arena_bytes * mb:>10.2f} MiB   (greedy by size)",
            f"weights           {self.weight_bytes * mb:>10.2f} MiB",
        ])

    __str__ = table

    def __repr__(self) -> str:
        return f"MemoryPlan(peak={self.peak_bytes} B, arena={self.arena_bytes} B, total={self.total_bytes} B)"


def _arena(intervals: dict) -> dict:
    """Greedy-by-size offset assignment: largest tensors first, lowest offset that fits."""
    placed: list = []  # (offset, size, start, stop)
    offsets: dict = {}
    for v, (start, stop, size) in sorted(intervals.items(), key=lambda kv: (-kv[1][2], kv[1][0])):
        clashes = sorted((o, s) for o, s, a, b in placed if not (b < start or stop < a))
        offset = 0
        for o, s in clashes:
            if offset + size <= o:
                break
            offset = max(offset, o + s)
        offsets[v] = offset
        placed.append((offset, size, start, stop))
    return offsets


def plan_memory(graph: Graph, *inputs: Any, info: Optional[dict] = None, dims: Optional[dict] = None,
                order: Optional[Sequence[int]] = None) -> MemoryPlan:
    """Liveness and arena plan of ``graph`` executed in its node order (or ``order``, a list of node outputs).

    Pass example ``inputs`` (they are run once to size every value), or ``info`` from
    :func:`measure_values`.
    """
    if info is None:
        info = measure_values(graph, *inputs, dims=dims)
    return MemoryPlan(graph, info, list(order) if order is not None else [n.output for n in graph.nodes])


def _greedy_order(graph: Graph, info: dict) -> list:
    nodes = list(graph.nodes)
    producer = {n.output: k for k, n in enumerate(nodes)}

    def owner(v: int) -> int:
        while v in info and info[v].alias_of is not None:
            v = info[v].alias_of
        return v

    consumers: dict = {}
    for k, n in enumerate(nodes):
        for i in set(n.inputs):
            if i in producer:
                consumers.setdefault(owner(i), set()).add(k)
    outputs = {owner(o) for o in graph.outputs}
    waiting = [sum(1 for i in set(n.inputs) if i in producer) for n in nodes]
    users: dict = {}
    for k, n in enumerate(nodes):
        for i in set(n.inputs):
            if i in producer:
                users.setdefault(producer[i], []).append(k)
    remaining = {o: set(c) for o, c in consumers.items()}
    ready = [k for k, w in enumerate(waiting) if w == 0]
    order: list = []
    done = [False] * len(nodes)
    while ready:
        best, best_key = None, None
        for k in ready:
            n = nodes[k]
            freed = 0
            for o in {owner(i) for i in n.inputs if i in producer}:
                rest = remaining.get(o, set())
                if o in info and o not in outputs and rest == {k}:  # k is its last reader
                    freed += info[o].nbytes
            key = (info[n.output].nbytes - freed, k)
            if best_key is None or key < best_key:
                best, best_key = k, key
        ready.remove(best)
        done[best] = True
        order.append(nodes[best].output)
        for o in {owner(i) for i in nodes[best].inputs if i in producer}:
            remaining.get(o, set()).discard(best)
        for u in users.get(best, ()):
            waiting[u] -= 1
            if waiting[u] == 0:
                ready.append(u)
    if len(order) != len(nodes):  # pragma: no cover - only for malformed graphs
        raise ValueError("graph has a cycle or a missing producer")
    return order


def schedule_for_memory(graph: Graph, *inputs: Any, info: Optional[dict] = None,
                        dims: Optional[dict] = None) -> tuple:
    """Reorder ``graph``'s ops to lower the peak of live intermediates; returns ``(graph, report)``.

    The returned graph has the same nodes, inputs, outputs and constants. Only ``nodes`` is
    reordered, and only when that lowers the simulated peak. ``report`` gives both peaks.
    """
    if any(n.op in RANDOM_OPS for n in graph.nodes):
        return graph, {"applied": False, "reason": "graph has random ops (their order fixes the random stream)"}
    if info is None:
        info = measure_values(graph, *inputs, dims=dims)
    before = MemoryPlan(graph, info, [n.output for n in graph.nodes])
    order = _greedy_order(graph, info)
    after = MemoryPlan(graph, info, order)
    report = {"peak_before": before.peak_bytes, "peak_after": after.peak_bytes,
              "arena_before": before.arena_bytes, "arena_after": after.arena_bytes}
    if after.peak_bytes >= before.peak_bytes:
        report["applied"] = False
        report["reason"] = "the original order already has the lowest peak found"
        return graph, report
    by_out = {n.output: n for n in graph.nodes}
    scheduled = Graph([by_out[o] for o in order], graph.inputs, graph.outputs, graph.constants)
    report["applied"] = True
    return scheduled, report
