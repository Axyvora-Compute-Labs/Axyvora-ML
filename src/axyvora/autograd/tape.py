"""TensorFlow-style gradient tapes on top of Axyvora's autograd engine.

Axyvora records the graph of every operation on a tensor that requires gradients, as PyTorch does.
:class:`GradientTape` adds TensorFlow's workflow on top of that graph::

    x = ax.tensor(3.0)                       # a constant: does not require gradients
    with ax.GradientTape() as tape:
        tape.watch(x)                        # differentiate with respect to it anyway
        y = x * x
    tape.gradient(y, x)                      # tensor(6.)

What a tape does:

* ``watch()`` makes a constant differentiable while the tape records, without changing it afterwards.
* Recording is switched on inside the ``with`` block, even within ``no_grad()`` code.
* A non-persistent tape frees the graph after one ``gradient()`` or ``jacobian()`` call. Pass
  ``persistent=True`` to call them several times.
* A gradient computed while another tape (or the same one) records can be differentiated again.
  Nest tapes to get second and higher derivatives.
* ``gradient()`` takes and returns nested structures (lists, dicts, ...). Non-scalar targets are
  summed, and sources the target does not depend on get ``None`` (or zeros with
  ``unconnected_gradients="zero"``).

One difference from TensorFlow: a tensor that requires gradients (a :class:`~axyvora.Parameter`)
is always recorded, so an operation on it that ran *before* the tape opened still contributes to
the gradient. ``stop_recording()`` pauses recording for the whole thread (it is ``no_grad()``),
not just this tape.
"""

from __future__ import annotations

import collections
import contextlib
import threading
from typing import Any, Iterator, Optional, Sequence

import numpy as np

from .._state import STATE
from .._tensor import Tensor, _make
from ..ops._helpers import xp_of
from ..tree import tree_flatten, tree_leaves, tree_unflatten

__all__ = ["GradientTape"]


class _Tapes(threading.local):
    def __init__(self) -> None:
        self.stack: list = []


_TAPES = _Tapes()


def _check_mode(unconnected_gradients: str) -> str:
    mode = str(getattr(unconnected_gradients, "value", unconnected_gradients)).lower()
    if mode not in ("none", "zero"):
        raise ValueError(f"unconnected_gradients must be 'none' or 'zero', got {unconnected_gradients!r}")
    return mode


def _tensors(tree: Any, what: str) -> list:
    leaves = tree_leaves(tree)
    for t in leaves:
        if not isinstance(t, Tensor):
            raise TypeError(f"{what} must be Tensors (or nested lists/dicts of Tensors), got {type(t).__name__}")
    return leaves


def _ones_like(t: Tensor) -> Tensor:
    return _make(xp_of(t.data).ones(t.shape, dtype=t.dtype))


def _zeros_like(t: Tensor) -> Tensor:
    return _make(xp_of(t.data).zeros(t.shape, dtype=t.dtype))


def _unit(shape: tuple, dtype: Any, like: Tensor, index: Any) -> Tensor:
    """A seed of zeros with ones at ``index`` (of the flattened or (batch, -1) view)."""
    xp = xp_of(like.data)
    size = int(np.prod(shape, dtype=np.int64))
    seed = xp.zeros((size,) if not isinstance(index, tuple) else (shape[0], size // max(shape[0], 1)), dtype=dtype)
    seed[index] = 1
    return _make(seed.reshape(shape))


def _leaves_up_to(td: Any, tree: Any) -> list:
    """The parts of ``tree`` at the leaf positions of treedef ``td``.

    A seed for one target can itself be a list of numbers, so ``output_gradients`` is split only
    as deep as the target's structure goes.
    """
    if td.kind == "*":
        return [tree]
    if td.kind is None:
        return []
    if isinstance(tree, dict) and td.kind in (dict, collections.OrderedDict):
        missing = [k for k in td.aux if k not in tree]
        if missing:
            raise ValueError(f"output_gradients is missing keys {missing}")
        return [x for k, c in zip(td.aux, td.children) for x in _leaves_up_to(c, tree[k])]
    if isinstance(tree, (list, tuple)) and len(tree) == len(td.children) and not isinstance(td.kind, str):
        return [x for c, sub in zip(td.children, tree) for x in _leaves_up_to(c, sub)]
    leaves, other = tree_flatten(tree)  # registered pytree nodes
    if other != td:
        raise ValueError(f"output_gradients has structure {other}, the target has {td}")
    return leaves


def _seed(target: Tensor, grad: Any) -> Tensor:
    if grad is None:
        return _ones_like(target)
    g = grad if isinstance(grad, Tensor) else _make(np.asarray(grad, dtype=target.dtype))
    if g.shape != target.shape:
        raise ValueError(f"output_gradients shape {g.shape} does not match target shape {target.shape}")
    return g if g.dtype == target.dtype else g.astype(target.dtype)


def _backward(targets: Sequence[Tensor], seeds: Sequence[Any], sources: Sequence[Tensor], retain: bool,
              create_graph: bool) -> list:
    """d(sum of targets weighted by seeds)/d(each source); ``None`` where a source is unconnected."""
    from .engine import run_backward

    pairs = [(t, _seed(t, s)) for t, s in zip(targets, seeds) if t.requires_grad]
    wanted = [i for i, s in enumerate(sources) if s.requires_grad]
    out: list = [None] * len(sources)
    if not pairs or not wanted:
        return out
    res = run_backward([t for t, _ in pairs], [g for _, g in pairs], [sources[i] for i in wanted],
                       accumulate=False, retain_graph=retain, create_graph=create_graph) or []
    for i, g in zip(wanted, res):
        if g is not None and not create_graph and g.requires_grad:
            g = g.detach()
        out[i] = g
    return out


class GradientTape:
    """Record operations in a ``with`` block and differentiate them afterwards.

    Args:
        persistent: allow several ``gradient()`` / ``jacobian()`` calls (the graph is kept until the
            tape is garbage-collected). A non-persistent tape allows one call and then frees it.
        watch_accessed_variables: when ``False``, only tensors passed to :meth:`watch` get
            gradients; other trainable tensors come back as ``None``.

    Example: a training step written the TensorFlow way::

        with ax.GradientTape() as tape:
            loss = loss_fn(model(x), y)
        params = list(model.parameters())
        grads = tape.gradient(loss, params)
        optimizer.apply_gradients(zip(grads, params))
    """

    def __init__(self, persistent: bool = False, watch_accessed_variables: bool = True) -> None:
        self._persistent = bool(persistent)
        self._watch_accessed = bool(watch_accessed_variables)
        self._watched: list[Tensor] = []
        self._flipped: list[Tensor] = []  # constants this tape made differentiable
        self._recording = False
        self._active = False
        self._used = False
        self._prev_grad: Optional[bool] = None

    # ------------------------------------------------------------------ #
    # recording
    # ------------------------------------------------------------------ #
    def __enter__(self) -> "GradientTape":
        if self._active:
            raise RuntimeError("this GradientTape is already recording; a tape cannot be entered twice")
        self._prev_grad = STATE.grad_enabled
        STATE.grad_enabled = True
        _TAPES.stack.append(self)
        self._active = self._recording = True
        for t in self._flipped:
            _set_flag(t, True)
        return self

    def __exit__(self, *exc: object) -> None:
        STATE.grad_enabled = bool(self._prev_grad)
        stack = _TAPES.stack
        if stack and stack[-1] is self:
            stack.pop()
        elif self in stack:
            stack.remove(self)
        self._active = self._recording = False
        self._restore_flags()

    def watch(self, tensor: Any) -> None:
        """Differentiate with respect to ``tensor`` (a Tensor or a nested structure of them)."""
        for t in _tensors(tensor, "watch() arguments"):
            if t.dtype.kind not in "fc":
                raise TypeError(f"only floating-point tensors can be watched (got {t.dtype})")
            if not any(w is t for w in self._watched):
                self._watched.append(t)
            if not t.requires_grad and not any(f is t for f in self._flipped):
                self._flipped.append(t)
                if self._recording:
                    _set_flag(t, True)

    @contextlib.contextmanager
    def stop_recording(self) -> Iterator[None]:
        """Run the block without recording (for example, to log a metric inside the tape)."""
        if not self._recording:
            raise RuntimeError("stop_recording() needs a tape that is recording (inside its `with` block)")
        prev = STATE.grad_enabled
        STATE.grad_enabled = False
        self._recording = False
        try:
            yield
        finally:
            STATE.grad_enabled = prev
            self._recording = True

    # ------------------------------------------------------------------ #
    # differentiation
    # ------------------------------------------------------------------ #
    def gradient(self, target: Any, sources: Any, output_gradients: Any = None,
                 unconnected_gradients: str = "none") -> Any:
        """Gradient of ``target`` (summed if it has several elements or is a structure) w.r.t. ``sources``.

        ``output_gradients`` weights each target (the vector of a vector-Jacobian product), with the
        same structure as ``target``. The result has the structure of ``sources``.
        """
        mode = _check_mode(unconnected_gradients)
        self._consume()
        flat_sources, treedef = tree_flatten(sources)
        _tensors(flat_sources, "sources")
        targets = _tensors(target, "target")
        if output_gradients is None:
            seeds: list = [None] * len(targets)
        else:
            seeds = _leaves_up_to(tree_flatten(target)[1], output_gradients)
            if len(seeds) != len(targets):
                raise ValueError(f"output_gradients has {len(seeds)} entries for {len(targets)} targets")
        create_graph = self._higher_order()
        with self._differentiable():
            grads = _backward(targets, seeds, self._allowed(flat_sources), self._persistent or create_graph,
                              create_graph)
        return tree_unflatten(treedef, [self._fill(g, s, mode) for g, s in zip(grads, flat_sources)])

    def jacobian(self, target: Tensor, sources: Any, unconnected_gradients: str = "none") -> Any:
        """Full Jacobian: for each source, a tensor of shape ``target.shape + source.shape``.

        It costs one backward pass per element of ``target``.
        """
        mode = _check_mode(unconnected_gradients)
        if not isinstance(target, Tensor):
            raise TypeError("jacobian() takes a single target Tensor")
        self._consume()
        flat_sources, treedef = tree_flatten(sources)
        _tensors(flat_sources, "sources")
        allowed = self._allowed(flat_sources)
        create_graph = self._higher_order()
        n = int(target.data.size)
        rows: list = [[] for _ in flat_sources]
        with self._differentiable():
            for k in range(n):
                last = k == n - 1
                grads = _backward([target], [_unit(tuple(target.shape), target.dtype, target, k)], allowed,
                                  (not last) or self._persistent or create_graph, create_graph)
                for i, g in enumerate(grads):
                    rows[i].append(g)
        out = []
        for src, row in zip(flat_sources, rows):
            out.append(self._stack(row, src, tuple(target.shape), mode))
        return tree_unflatten(treedef, out)

    def batch_jacobian(self, target: Tensor, source: Tensor, unconnected_gradients: str = "none") -> Optional[Tensor]:
        """Per-example Jacobians: ``(batch, *target.shape[1:], *source.shape[1:])``.

        Assumes example ``i`` of ``target`` depends only on example ``i`` of ``source`` (true for
        any model without batch-wide statistics). Costs one backward pass per element of
        ``target[0]`` instead of one per element of ``target``.
        """
        mode = _check_mode(unconnected_gradients)
        if not isinstance(target, Tensor) or not isinstance(source, Tensor):
            raise TypeError("batch_jacobian() takes a target Tensor and a source Tensor")
        if target.ndim < 1 or source.ndim < 1 or target.shape[0] != source.shape[0]:
            raise ValueError(f"target {target.shape} and source {source.shape} need the same batch dimension")
        self._consume()
        b = target.shape[0]
        per = int(np.prod(target.shape[1:], dtype=np.int64))
        create_graph = self._higher_order()
        (allowed,) = self._allowed([source])
        cols: list = []
        with self._differentiable():
            for j in range(per):
                last = j == per - 1
                (g,) = _backward([target], [_unit(tuple(target.shape), target.dtype, target, (slice(None), j))],
                                 [allowed],
                                 (not last) or self._persistent or create_graph, create_graph)
                cols.append(g)
        if cols and all(g is None for g in cols) and mode == "none":
            return None
        from .. import ops

        filled = [g if g is not None else _zeros_like(source) for g in cols]
        if not filled:
            return _make(np.zeros((b,) + tuple(target.shape[1:]) + tuple(source.shape[1:]), dtype=source.dtype))
        jac = ops.stack(filled, 1)  # (batch, per, *source.shape[1:])
        return jac.reshape((b,) + tuple(target.shape[1:]) + tuple(source.shape[1:]))

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _consume(self) -> None:
        if self._used and not self._persistent:
            raise RuntimeError("a non-persistent GradientTape can only compute one set of gradients; "
                               "use GradientTape(persistent=True) to call gradient()/jacobian() again")
        if not self._persistent:
            self._used = True

    def _higher_order(self) -> bool:
        """Record the gradient computation itself when any tape on this thread is recording."""
        return any(t._recording for t in _TAPES.stack)

    def _allowed(self, sources: Sequence[Tensor]) -> list:
        if self._watch_accessed:
            return list(sources)
        # only watched tensors: give the others a stand-in that is not part of any graph
        return [s if any(w is s for w in self._watched) else _make(s.data) for s in sources]

    @staticmethod
    def _fill(g: Optional[Tensor], src: Tensor, mode: str) -> Optional[Tensor]:
        if g is None and mode == "zero":
            return _zeros_like(src)
        return g

    @staticmethod
    def _stack(row: list, src: Tensor, tshape: tuple, mode: str) -> Optional[Tensor]:
        if row and all(g is None for g in row) and mode == "none":
            return None
        if not row:
            return _make(np.zeros(tshape + tuple(src.shape), dtype=src.dtype))
        from .. import ops

        filled = [g if g is not None else _zeros_like(src) for g in row]
        return ops.stack(filled, 0).reshape(tshape + tuple(src.shape))

    @contextlib.contextmanager
    def _differentiable(self) -> Iterator[None]:
        """Watched constants require gradients for the duration of a gradient computation."""
        flipped = [t for t in self._flipped if not t.requires_grad]
        for t in flipped:
            _set_flag(t, True)
        try:
            yield
        finally:
            for t in flipped:
                if not _needed_elsewhere(t, None):
                    _set_flag(t, False)

    def _restore_flags(self) -> None:
        for t in self._flipped:
            if not _needed_elsewhere(t, self):
                _set_flag(t, False)

    def __repr__(self) -> str:
        state = "recording" if self._recording else ("active" if self._active else "closed")
        return f"GradientTape(persistent={self._persistent}, {state}, watched={len(self._watched)})"


def _set_flag(t: Tensor, value: bool) -> None:
    if t._ctx is None:  # only leaves; a constant that is watched is always a leaf
        t.requires_grad = value


def _needed_elsewhere(t: Tensor, me: Optional[GradientTape]) -> bool:
    """Another tape on this thread is recording and also watches ``t``."""
    return any(tape is not me and tape._recording and any(f is t for f in tape._flipped) for tape in _TAPES.stack)
