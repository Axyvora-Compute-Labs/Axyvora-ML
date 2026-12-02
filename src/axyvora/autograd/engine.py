"""Reverse-mode automatic differentiation engine."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

from .._state import STATE, set_grad_enabled
from .._tensor import Tensor, _make, _to_array
from ..ops.indexing import GetItem as _GetItem

TensorOrTensors = Union[Tensor, Sequence[Tensor]]


def _as_list(x: Any) -> list:
    if x is None:
        return []
    if isinstance(x, Tensor):
        return [x]
    return list(x)


def _toposort(roots: Sequence[Tensor]) -> list[Tensor]:
    """Iterative DFS post-order over the graph (inputs before outputs)."""
    order: list[Tensor] = []
    visited: set[int] = set()
    stack: list[tuple[Tensor, bool]] = [(r, False) for r in reversed(roots)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        nid = id(node)
        if nid in visited:
            continue
        visited.add(nid)
        stack.append((node, True))
        ctx = node._ctx
        if ctx is not None:
            for p in ctx.parents:
                if p.requires_grad and id(p) not in visited:
                    stack.append((p, False))
    return order


def _reaches(order: list[Tensor], targets: set[int]) -> set[int]:
    """ids of nodes from which at least one target is reachable via parents."""
    good: set[int] = set()
    for node in order:  # inputs come first, so parents are processed before children
        nid = id(node)
        if nid in targets:
            good.add(nid)
            continue
        ctx = node._ctx
        if ctx is not None and any(id(p) in good for p in ctx.parents):
            good.add(nid)
    return good


def _apply_hooks(t: Tensor, g: Tensor) -> Tensor:
    extra = t._extra
    if extra and extra.get("hooks"):
        for hook in list(extra["hooks"]):
            res = hook(g)
            if res is not None:
                g = res
    return g


def _seed(root: Tensor, grad: Any) -> Tensor:
    if grad is None:
        if root.data.size != 1:
            raise RuntimeError(
                f"grad can be implicitly created only for scalar outputs (got shape {root.shape}); "
                "pass `gradient=`"
            )
        from .. import ops

        return ops.ones_like(root)
    if isinstance(grad, Tensor):
        g = grad
    else:
        g = _make(_to_array(grad, dtype=root.dtype))
    if g.shape != root.shape:
        raise RuntimeError(f"gradient shape {g.shape} does not match output shape {root.shape}")
    return g


def run_backward(
    roots: Sequence[Tensor],
    root_grads: Sequence[Tensor],
    inputs: Optional[Sequence[Tensor]],
    accumulate: bool,
    retain_graph: bool,
    create_graph: bool,
) -> Optional[list[Optional[Tensor]]]:
    order = _toposort(roots)
    grads: dict[int, Tensor] = {}
    for r, g in zip(roots, root_grads):
        rid = id(r)
        grads[rid] = grads[rid] + g if rid in grads else g

    input_pos: dict[int, list[int]] = {}
    if inputs is not None:
        for i, t in enumerate(inputs):
            input_pos.setdefault(id(t), []).append(i)
        relevant = _reaches(order, set(input_pos))
    else:
        relevant = None
    results: Optional[list[Optional[Tensor]]] = [None] * len(inputs) if inputs is not None else None

    # Fast path (no graph being recorded, no tracer): gradients are summed in place into
    # buffers the engine owns, and slice gradients are scattered straight into one buffer
    # instead of materialising a full-size zero tensor per slice (O(T) instead of O(T^2)
    # memory traffic for RNN-style code that indexes one tensor many times).
    obs = STATE.observer
    fast = not create_graph and (obs is None or not getattr(obs, "records_ops", True))
    owned: set[int] = set()

    def accumulate_into(p: Tensor, pg: Tensor) -> None:
        pid = id(p)
        prev = grads.get(pid)
        if prev is None:
            grads[pid] = pg
        elif fast and id(prev) in owned:
            prev.data += pg.data
        elif fast:
            buf = _make(prev.data + pg.data)
            owned.add(id(buf))
            grads[pid] = buf
        else:
            grads[pid] = prev + pg

    with set_grad_enabled(create_graph):
        for node in reversed(order):
            nid = id(node)
            g = grads.pop(nid, None)
            if g is None:
                continue
            owned.discard(id(g))
            g = _apply_hooks(node, g)
            if results is not None and nid in input_pos:
                for i in input_pos[nid]:
                    results[i] = g
            ctx = node._ctx
            if ctx is None:  # leaf
                if accumulate:
                    gg = g if create_graph else (g.detach() if g.requires_grad else g)
                    node.grad = gg if node.grad is None else node.grad + gg
                continue
            if accumulate and node._extra and node._extra.get("retain_grad"):
                node.grad = g if node.grad is None else node.grad + g
            if relevant is not None and nid not in relevant:
                continue
            if ctx.released:
                raise RuntimeError(
                    "Trying to backward through the graph a second time (or directly access saved "
                    "tensors after they have already been freed). Specify retain_graph=True."
                )
            if fast and ctx.fn is _GetItem:
                _scatter_slice_grad(ctx, g, grads, owned, relevant)
                if not retain_graph:
                    ctx.release()
                continue
            in_grads = ctx.fn.backward(ctx, g)
            if not isinstance(in_grads, tuple):
                in_grads = (in_grads,)
            parents = ctx.parents
            if len(in_grads) != len(parents):
                raise RuntimeError(
                    f"{ctx.fn.op_name}.backward returned {len(in_grads)} gradients for {len(parents)} inputs"
                )
            for p, pg in zip(parents, in_grads):
                if pg is None or not p.requires_grad:
                    continue
                if relevant is not None and id(p) not in relevant:
                    continue
                if pg.shape != p.shape:
                    raise RuntimeError(
                        f"{ctx.fn.op_name}.backward returned a gradient of shape {pg.shape} "
                        f"for an input of shape {p.shape}"
                    )
                if pg.dtype != p.dtype:
                    pg = pg.astype(p.dtype)
                accumulate_into(p, pg)
            if not retain_graph:
                ctx.release()
    return results


def _scatter_slice_grad(ctx: Any, g: Tensor, grads: dict, owned: set, relevant: Optional[set]) -> None:
    """Accumulate the gradient of ``x[index]`` directly into an engine-owned buffer for ``x``."""
    from ..ops._helpers import decode_index, xp_of

    x, *idx = ctx.parents
    if not x.requires_grad or (relevant is not None and id(x) not in relevant):
        return
    pid = id(x)
    buf = grads.get(pid)
    if buf is None or id(buf) not in owned:
        xp = xp_of(g.data)
        data = xp.zeros(x.shape, dtype=x.dtype)
        if buf is not None:
            data += buf.data
        buf = _make(data)
        grads[pid] = buf
        owned.add(id(buf))
    index = decode_index(ctx.attrs["spec"], [t.data for t in idx], expand_bool=True)
    gd = g.data if g.dtype == x.dtype else g.data.astype(x.dtype)
    if idx:
        xp_of(buf.data).add.at(buf.data, index, gd)
    else:
        buf.data[index] += gd


def backward(
    tensors: TensorOrTensors,
    grad_tensors: Any = None,
    retain_graph: Optional[bool] = None,
    create_graph: bool = False,
    inputs: Optional[TensorOrTensors] = None,
) -> None:
    """Accumulate gradients of ``tensors`` into the ``.grad`` of graph leaves."""
    obs = STATE.observer
    if obs is not None:
        obs.stateful_backward()
    roots = _as_list(tensors)
    gts = _as_list(grad_tensors) if grad_tensors is not None else [None] * len(roots)
    if len(gts) != len(roots):
        raise ValueError("grad_tensors must match tensors in length")
    for r in roots:
        if not r.requires_grad:
            raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
    seeds = [_seed(r, g) for r, g in zip(roots, gts)]
    if retain_graph is None:
        retain_graph = create_graph
    if inputs is not None:
        inp = _as_list(inputs)
        res = run_backward(roots, seeds, inp, accumulate=False, retain_graph=retain_graph,
                           create_graph=create_graph)
        for t, g in zip(inp, res or []):
            if g is not None:
                gg = g if create_graph else g.detach()
                t.grad = gg if t.grad is None else t.grad + gg
        return
    run_backward(roots, seeds, None, accumulate=True, retain_graph=retain_graph, create_graph=create_graph)


def grad(
    outputs: TensorOrTensors,
    inputs: TensorOrTensors,
    grad_outputs: Any = None,
    retain_graph: Optional[bool] = None,
    create_graph: bool = False,
    allow_unused: bool = False,
) -> tuple[Optional[Tensor], ...]:
    """Compute and return d(outputs)/d(inputs) without touching ``.grad``.

    With ``create_graph=True`` the returned gradients are themselves
    differentiable, enabling higher-order derivatives.
    """
    outs = _as_list(outputs)
    ins = _as_list(inputs)
    gos = _as_list(grad_outputs) if grad_outputs is not None else [None] * len(outs)
    if len(gos) != len(outs):
        raise ValueError("grad_outputs must match outputs in length")
    for t in ins:
        if not t.requires_grad:
            raise RuntimeError("One of the differentiated Tensors does not require grad")
    pairs = [(o, g) for o, g in zip(outs, gos) if o.requires_grad]
    if retain_graph is None:
        retain_graph = create_graph
    if not pairs:
        res: list[Optional[Tensor]] = [None] * len(ins)
    else:
        seeds = [_seed(o, g) for o, g in pairs]
        res = run_backward([o for o, _ in pairs], seeds, ins, accumulate=False,
                           retain_graph=retain_graph, create_graph=create_graph) or []
    if not allow_unused and any(r is None for r in res):
        raise RuntimeError(
            "One of the differentiated Tensors appears to not have been used in the graph. "
            "Set allow_unused=True if this is the desired behavior."
        )
    return tuple(res)
