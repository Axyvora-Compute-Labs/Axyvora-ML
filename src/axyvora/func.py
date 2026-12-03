"""Composable function transforms (JAX style).

All transforms accept and return pytrees, and compose freely::

    d2f = ax.grad(ax.grad(f))                 # higher-order derivatives
    H   = ax.hessian(loss)(params)            # Hessians
    per_example = ax.vmap(ax.grad(loss), in_axes=(None, 0, 0))
    fast_step  = ax.jit(ax.value_and_grad(loss))

Nesting works because every backward rule is written with differentiable
tensor operations: when an outer transform is tracking an input, inner
transforms keep the graph of their gradients (``create_graph``).
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from . import ops as _ops
from ._state import RNG, STATE, enable_grad, is_grad_enabled
from ._tensor import Function, Tensor, _make, tensor
from .autograd.engine import backward as _backward
from .autograd.engine import grad as _autograd_grad
from .tree import tree_flatten, tree_map, tree_unflatten

__all__ = [
    "grad", "value_and_grad", "vjp", "jvp", "jacrev", "jacfwd", "jacobian", "hessian", "vmap",
    "checkpoint", "checkpoint_sequential", "functional_call", "stop_gradient",
]

ArgNums = Union[int, Sequence[int]]

stop_gradient = _ops.stop_gradient


def _diff_leaf(x: Any) -> tuple[Tensor, bool]:
    """Make a fresh differentiable stand-in for ``x``. Returns ``(tensor, nested)``."""
    if isinstance(x, Tensor):
        if x.dtype.kind not in "fc":
            raise TypeError(f"can only differentiate with respect to floating point inputs, got {x.dtype}")
        if x.requires_grad and is_grad_enabled():
            return _ops.identity(x), True  # stay connected to an outer transform
        t = _ops.stop_gradient(x)
        t.requires_grad = True
        return t, False
    arr = np.asarray(x)
    if arr.dtype.kind not in "fc":
        raise TypeError(
            f"can only differentiate with respect to floating point inputs, got {arr.dtype} "
            "(pass e.g. 1.0 instead of 1)"
        )
    t = tensor(x)
    t.requires_grad = True
    return t, False


def _prepare(args: Sequence[Any], argnums: ArgNums):
    nums = (argnums,) if isinstance(argnums, int) else tuple(argnums)
    args = list(args)
    flat: list[Tensor] = []
    specs = []
    nested = False
    for i in nums:
        if i >= len(args):
            raise ValueError(f"argnums={argnums} but the function was called with {len(args)} arguments")
        leaves, td = tree_flatten(args[i])
        new = []
        for leaf in leaves:
            t, n = _diff_leaf(leaf)
            nested |= n
            new.append(t)
        args[i] = tree_unflatten(td, new)
        specs.append((td, len(new)))
        flat.extend(new)
    return args, flat, specs, nested


def _regroup(grads: Sequence[Tensor], specs: list, argnums: ArgNums) -> Any:
    out = []
    pos = 0
    for td, n in specs:
        out.append(tree_unflatten(td, grads[pos:pos + n]))
        pos += n
    return out[0] if isinstance(argnums, int) else tuple(out)


def _fill(grads: Sequence[Optional[Tensor]], like: Sequence[Tensor]) -> list[Tensor]:
    return [g if g is not None else _ops.zeros_like(x) for g, x in zip(grads, like)]


def _detach_tree(tree: Any) -> Any:
    return tree_map(lambda v: v.detach() if isinstance(v, Tensor) else v, tree)


def value_and_grad(fun: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False,
                   create_graph: Optional[bool] = None) -> Callable[..., Any]:
    """Return ``f(*args) -> (value, grads)`` (or ``((value, aux), grads)`` with ``has_aux``).

    ``fun`` must return a scalar tensor. ``create_graph=None`` (default) keeps the
    gradient graph only when an enclosing transform needs it; pass ``True`` for
    e.g. gradient penalties that are later back-propagated into parameters.
    """

    @functools.wraps(fun)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        new_args, flat, specs, nested = _prepare(args, argnums)
        with enable_grad():
            out = fun(*new_args, **kwargs)
        if has_aux:
            if not (isinstance(out, (tuple, list)) and len(out) == 2):
                raise TypeError("has_aux=True requires fun to return a pair (value, aux)")
            value, aux = out
        else:
            value, aux = out, None
        if not isinstance(value, Tensor) or value.numel() != 1:
            raise TypeError(
                "grad requires a function returning a scalar tensor; "
                f"got {type(value).__name__} with shape {getattr(value, 'shape', None)}"
            )
        cg = nested if create_graph is None else create_graph
        if value.requires_grad:
            raw = _autograd_grad(value, flat, create_graph=cg, retain_graph=cg, allow_unused=True)
        else:
            raw = (None,) * len(flat)
        grads = _regroup(_fill(raw, flat), specs, argnums)
        if not cg:
            value = value.detach()
            aux = _detach_tree(aux)
        return ((value, aux) if has_aux else value), grads

    return wrapped


def grad(fun: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False,
         create_graph: Optional[bool] = None) -> Callable[..., Any]:
    """Return a function computing the gradient of scalar-valued ``fun``.

    Example::

        df = ax.grad(lambda x: (x ** 3).sum())
        ddf = ax.grad(lambda x: df(x).sum())
    """
    vg = value_and_grad(fun, argnums, has_aux, create_graph)

    @functools.wraps(fun)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        res, g = vg(*args, **kwargs)
        if has_aux:
            return g, res[1]
        return g

    return wrapped


def vjp(fun: Callable[..., Any], *primals: Any, has_aux: bool = False) -> tuple:
    """Return ``(out, vjp_fn)`` (plus ``aux``) where ``vjp_fn(cotangent)`` gives one
    gradient per primal."""
    new_args, flat, specs, nested = _prepare(primals, tuple(range(len(primals))))
    with enable_grad():
        out = fun(*new_args)
    aux = None
    if has_aux:
        out, aux = out
    out_leaves, out_td = tree_flatten(out)

    def vjp_fn(cotangent: Any) -> tuple:
        ct_leaves, ct_td = tree_flatten(cotangent)
        if len(ct_leaves) != len(out_leaves):
            raise ValueError("cotangent structure does not match the function output")
        outs, cts = [], []
        for o, c in zip(out_leaves, ct_leaves):
            if isinstance(o, Tensor) and o.requires_grad:
                outs.append(o)
                cts.append(c if isinstance(c, Tensor) else tensor(np.asarray(c), dtype=o.dtype))
        cg = nested or is_grad_enabled() and any(isinstance(c, Tensor) and c.requires_grad for c in cts)
        if outs:
            raw = _autograd_grad(outs, flat, grad_outputs=cts, retain_graph=True, create_graph=cg,
                                 allow_unused=True)
        else:
            raw = (None,) * len(flat)
        return _regroup(_fill(raw, flat), specs, tuple(range(len(primals))))

    shown = out if nested else _detach_tree(out)
    return (shown, vjp_fn, aux) if has_aux else (shown, vjp_fn)


def jvp(fun: Callable[..., Any], primals: Sequence[Any], tangents: Sequence[Any]) -> tuple[Any, Any]:
    """Forward-mode Jacobian-vector product ``(f(x), J(x) @ v)``.

    Implemented with the double-VJP trick on top of reverse mode.
    """
    primals = tuple(primals)
    tangents = tuple(tangents)
    if len(primals) != len(tangents):
        raise ValueError("primals and tangents must have the same length")
    new_args, flat, specs, nested = _prepare(primals, tuple(range(len(primals))))
    t_flat: list[Tensor] = []
    for p, t in zip(primals, tangents):
        pl, _ = tree_flatten(p)
        tl, _ = tree_flatten(t)
        if len(pl) != len(tl):
            raise ValueError("tangent structure does not match primal structure")
        for pv, tv in zip(pl, tl):
            dtype = pv.dtype if isinstance(pv, Tensor) else None
            t_flat.append(tv if isinstance(tv, Tensor) else tensor(np.asarray(tv), dtype=dtype))
    with enable_grad():
        out = fun(*new_args)
        out_leaves, out_td = tree_flatten(out)
        diff_idx = [i for i, o in enumerate(out_leaves) if isinstance(o, Tensor) and o.requires_grad]
        us = []
        for i in diff_idx:
            u = _ops.zeros_like(out_leaves[i])
            u.requires_grad = True
            us.append(u)
        tangent_out: list[Any] = [_ops.zeros_like(o) if isinstance(o, Tensor) else 0.0 for o in out_leaves]
        if diff_idx:
            gs = _autograd_grad([out_leaves[i] for i in diff_idx], flat, grad_outputs=us, create_graph=True,
                                allow_unused=True)
            pairs = [(g, t) for g, t in zip(gs, t_flat) if g is not None and g.requires_grad]
            if pairs:
                jv = _autograd_grad([g for g, _ in pairs], us, grad_outputs=[t.astype(g.dtype) for g, t in pairs],
                                    create_graph=nested, allow_unused=True)
                for i, v in zip(diff_idx, jv):
                    if v is not None:
                        tangent_out[i] = v
    primal_out = out if nested else _detach_tree(out)
    if not nested:
        tangent_out = [t.detach() if isinstance(t, Tensor) else t for t in tangent_out]
    return primal_out, tree_unflatten(out_td, tangent_out)


def jacrev(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]:
    """Jacobian via reverse mode: result shape ``out.shape + in.shape``."""

    @functools.wraps(fun)
    def wrapped(*args: Any) -> Any:
        new_args, flat, specs, nested = _prepare(args, argnums)
        with enable_grad():
            out = fun(*new_args)
        if not isinstance(out, Tensor):
            raise TypeError("jacrev currently supports functions returning a single tensor")
        n_out = out.numel()
        rows: list[list[Tensor]] = [[] for _ in flat]
        for i in range(n_out):
            seed = np.zeros(out.shape, dtype=out.dtype)
            seed.reshape(-1)[i] = 1
            if out.requires_grad:
                gs = _autograd_grad(out, flat, grad_outputs=_make(seed), retain_graph=True, create_graph=nested,
                                    allow_unused=True)
            else:
                gs = (None,) * len(flat)
            for k, (g, x) in enumerate(zip(gs, flat)):
                rows[k].append(g if g is not None else _ops.zeros_like(x))
        jacs = [_ops.stack(r, axis=0).reshape(out.shape + x.shape) for r, x in zip(rows, flat)]
        if not nested:
            jacs = [j.detach() for j in jacs]
        return _regroup(jacs, specs, argnums)

    return wrapped


def jacfwd(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]:
    """Jacobian with the same layout as :func:`jacrev` (computed in reverse mode)."""
    return jacrev(fun, argnums)


jacobian = jacrev


def hessian(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]:
    """Hessian of scalar ``fun``: shape ``in.shape + in.shape``."""
    return jacfwd(jacrev(fun, argnums), argnums)


def _axis_size(tree: Any, axis: Optional[int]) -> Optional[int]:
    if axis is None:
        return None
    sizes = {leaf.shape[axis] for leaf in tree_flatten(tree)[0] if isinstance(leaf, Tensor)}
    sizes |= {np.shape(leaf)[axis] for leaf in tree_flatten(tree)[0] if isinstance(leaf, np.ndarray)}
    if len(sizes) > 1:
        raise ValueError(f"vmap: inconsistent sizes {sizes} along the mapped axis")
    return sizes.pop() if sizes else None


def vmap(fun: Callable[..., Any], in_axes: Any = 0, out_axes: int = 0, method: str = "auto") -> Callable[..., Any]:
    """Vectorising map: apply ``fun`` to slices along ``in_axes`` and stack the results.

    ``in_axes`` is an int/None for every argument or a tuple with one entry per
    argument (``None`` = broadcast the argument).

    ``method="auto"`` (default) traces ``fun`` once on a single example and runs
    the traced graph on the whole batch with per-op batching rules (ops without a
    rule run per example inside the batched graph; see :mod:`axyvora.batching`).
    If ``fun`` cannot be traced (data-dependent Python control flow, non-tensor
    outputs) or vmap is used inside a traced function, it falls back to a loop
    over examples. ``method="loop"`` forces the loop. Results are identical and
    differentiable either way.
    """
    if method not in ("auto", "loop"):
        raise ValueError("method must be 'auto' or 'loop'")

    @functools.wraps(fun)
    def wrapped(*args: Any) -> Any:
        if method == "auto":
            res = _vmap_batched(fun, args, in_axes, out_axes)
            if res is not _FALLBACK:
                return res
        return _vmap_loop(*args)

    def _vmap_loop(*args: Any) -> Any:
        axes = tuple(in_axes) if isinstance(in_axes, (tuple, list)) else (in_axes,) * len(args)
        if len(axes) != len(args):
            raise ValueError("in_axes must have one entry per positional argument")
        sizes = {s for s in (_axis_size(a, ax_) for a, ax_ in zip(args, axes)) if s is not None}
        if not sizes:
            raise ValueError("vmap needs at least one mapped tensor argument")
        if len(sizes) > 1:
            raise ValueError(f"vmap got inconsistent sizes {sizes} for mapped axes")
        n = sizes.pop()

        def take(v: Any, i: int, ax_: Optional[int]) -> Any:
            if ax_ is None:
                return v
            if isinstance(v, np.ndarray):
                v = _make(v)
            if isinstance(v, Tensor):
                a = ax_ % v.ndim
                return v[(slice(None),) * a + (i,)]
            return v

        results = []
        for i in range(n):
            sliced = [tree_map(lambda v, a=a, i=i: take(v, i, a), arg) if a is not None else arg
                      for arg, a in zip(args, axes)]
            results.append(fun(*sliced))
        leaves0, td = tree_flatten(results[0])
        cols = [tree_flatten(r)[0] for r in results]
        stacked = []
        for k in range(len(leaves0)):
            items = [c[k] if isinstance(c[k], Tensor) else tensor(c[k]) for c in cols]
            stacked.append(_ops.stack(items, axis=out_axes))
        return tree_unflatten(td, stacked)

    return wrapped


_FALLBACK = object()


def _vmap_batched(fun: Callable[..., Any], args: tuple, in_axes: Any, out_axes: int) -> Any:
    from ._state import STATE
    from .batching import run_batched
    from .jit.api import trace
    from .jit.tracer import TracingError

    if STATE.observer is not None:  # inside jit / another trace: the loop records ops correctly
        return _FALLBACK
    axes = tuple(in_axes) if isinstance(in_axes, (tuple, list)) else (in_axes,) * len(args)
    if len(axes) != len(args):
        raise ValueError("in_axes must have one entry per positional argument")
    sizes = {s for s in (_axis_size(a, ax_) for a, ax_ in zip(args, axes)) if s is not None}
    if not sizes:
        raise ValueError("vmap needs at least one mapped tensor argument")
    if len(sizes) > 1:
        raise ValueError(f"vmap got inconsistent sizes {sizes} for mapped axes")
    n = sizes.pop()
    if n == 0:
        return _FALLBACK

    def to_tensor(v: Any) -> Any:
        return _make(v) if isinstance(v, np.ndarray) else v

    moved = []  # mapped axis -> 0
    for arg, a in zip(args, axes):
        arg = tree_map(to_tensor, arg)
        if a is not None:
            arg = tree_map(lambda v, a=a: _ops.moveaxis(v, a % v.ndim, 0) if isinstance(v, Tensor) else v, arg)
        moved.append(arg)
    example = [tree_map(lambda v: v[0] if isinstance(v, Tensor) else v, arg) if a is not None else arg
               for arg, a in zip(moved, axes)]
    try:
        tr = trace(fun, *example)
    except (TracingError, TypeError, ValueError):
        return _FALLBACK
    if tr.statics:
        return _FALLBACK
    leaves, batched = [], []
    for arg, a in zip(moved, axes):
        for leaf in tree_flatten(arg)[0]:
            if isinstance(leaf, (Tensor, np.ndarray)):
                leaves.append(leaf if isinstance(leaf, Tensor) else _make(leaf))
                batched.append(a is not None)
    outs, obatched = run_batched(tr.graph, leaves, batched, n)
    final = []
    for o, b in zip(outs, obatched):
        if not b:
            o = _ops.broadcast_to(o[None], (n,) + o.shape)
        if out_axes != 0:
            o = _ops.moveaxis(o, 0, out_axes % o.ndim)
        final.append(o)
    return tree_unflatten(tr.out_def, final)


# --------------------------------------------------------------------------- #
# gradient checkpointing
# --------------------------------------------------------------------------- #
class _Checkpoint(Function):
    """Runs ``fn`` without storing activations; recomputes them during backward."""

    op_name = "Checkpoint"

    @staticmethod
    def forward(ctx, *arrays, fn, n_tensors):
        ctx.rng_state = RNG.generator.bit_generator.state
        ts = [_make(a) for a in arrays]
        from ._state import no_grad

        with no_grad():
            out = fn(*ts)
        if not isinstance(out, Tensor):
            raise TypeError("checkpointed functions must return a single tensor")
        return out.data

    @staticmethod
    def backward(ctx, g):
        create = is_grad_enabled()
        saved = RNG.generator.bit_generator.state
        RNG.generator.bit_generator.state = ctx.rng_state
        try:
            xs = []
            for p in ctx.inputs:
                x = _ops.stop_gradient(p)
                x.requires_grad = p.requires_grad
                xs.append(x)
            with enable_grad():
                out = ctx.attrs["fn"](*xs)
            if out.requires_grad:
                _backward(out, g, create_graph=create)
        finally:
            RNG.generator.bit_generator.state = saved
        grads = tuple(x.grad if x.requires_grad else None for x in xs)
        return grads


def checkpoint(fn: Callable[..., Tensor], *args: Tensor) -> Tensor:
    """Gradient checkpointing: trade compute for memory.

    Activations inside ``fn`` are not stored; they are recomputed during the
    backward pass (with the same random state, so dropout is consistent).
    Gradients of parameters used inside ``fn`` are accumulated into their
    ``.grad`` (PyTorch "reentrant" semantics), so use it with ``loss.backward()``.
    """
    tensors = [a if isinstance(a, Tensor) else tensor(a) for a in args]
    if STATE.observer is not None:  # tracing: just inline the computation
        return fn(*tensors)
    if is_grad_enabled() and not any(t.requires_grad for t in tensors):
        # No input needs a gradient, but parameters inside ``fn`` may: make the node part of the
        # autograd graph anyway (through a detached copy of the first input), or their
        # gradients would never be computed.
        for i, t in enumerate(tensors):
            if t.data.dtype.kind == "f":
                tensors[i] = _ops.stop_gradient(t)
                tensors[i].requires_grad = True
                break
    return _Checkpoint.apply(*tensors, fn=fn, n_tensors=len(tensors))


def checkpoint_sequential(functions: Any, segments: int, x: Tensor) -> Tensor:
    """Run ``functions`` (a sequence of callables or an ``nn.Sequential``) in ``segments`` checkpointed chunks.

    Only the activations at the ``segments`` boundaries are kept for backward; everything inside a
    chunk is recomputed. With ``n`` layers, ``segments ~ sqrt(n)`` minimises memory
    (Chen et al. 2016). Without gradients (or while tracing) the functions simply run in order.
    """
    fns = list(functions)
    if not fns:
        return x
    segments = max(1, min(int(segments), len(fns)))
    if not is_grad_enabled() or STATE.observer is not None:
        for f in fns:
            x = f(x)
        return x
    bounds = [round(i * len(fns) / segments) for i in range(segments + 1)]

    def run(chunk: list) -> Callable[[Tensor], Tensor]:
        def go(h: Tensor) -> Tensor:
            for f in chunk:
                h = f(h)
            return h

        return go

    for a, b in zip(bounds, bounds[1:]):
        x = checkpoint(run(fns[a:b]), x)
    return x


# --------------------------------------------------------------------------- #
# stateless module calls
# --------------------------------------------------------------------------- #
def functional_call(module: Any, params: dict, args: Any = (), kwargs: Optional[dict] = None) -> Any:
    """Call ``module`` with its parameters/buffers temporarily replaced by ``params``.

    ``params`` maps dotted names (as in ``module.state_dict()``) to tensors, which
    makes ``ax.grad`` / ``ax.vmap`` usable with ordinary ``nn.Module`` code::

        params = dict(model.named_parameters())
        grads = ax.grad(lambda p: loss_fn(ax.func.functional_call(model, p, (x,)), y))(params)
    """
    kwargs = kwargs or {}
    if not isinstance(args, tuple):
        args = (args,)
    originals = []
    try:
        for name, value in params.items():
            *path, attr = name.split(".")
            owner = module
            for p in path:
                owner = getattr(owner, p)
            if attr in owner._parameters:
                store = owner._parameters
            elif attr in owner._buffers:
                store = owner._buffers
            else:
                raise KeyError(f"{name!r} is not a parameter or buffer of {type(module).__name__}")
            originals.append((store, attr, store[attr]))
            store[attr] = value
        return module(*args, **kwargs)
    finally:
        for store, attr, value in reversed(originals):
            store[attr] = value
