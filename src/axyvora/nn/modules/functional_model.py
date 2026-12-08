"""Keras-style functional models: wire layers together on symbolic inputs, then run the graph.

::

    inputs = nn.Input(shape=(784,))
    h = nn.ReLU()(nn.Linear(784, 128)(inputs))
    outputs = nn.Linear(128, 10)(h)
    model = nn.Model(inputs, outputs)          # an ordinary Module: train, save, export, compile
    model(ax.randn(32, 784)).shape             # (32, 10)

Calling a module on a :class:`SymbolicTensor` records a node instead of computing; the node's
output shape is inferred right away by running the module on two small example batches (in
eval mode, without gradients, leaving no trace in the module), so a mismatched layer fails where
it is wired, not at the first batch. Graphs can have several inputs and outputs (lists or
dicts), share a layer between branches, nest other models, and use ``+ - * / @``, unary minus
and indexing on symbolic tensors. Use :class:`Lambda` to apply any other function.
"""

from __future__ import annotations

import operator
from typing import Any, Callable, Optional

import numpy as np

from ..._state import RNG, no_grad
from ..._tensor import Tensor, _make
from ...tree import tree_flatten, tree_leaves, tree_unflatten
from . import module as _module
from .module import Module, ModuleList

__all__ = ["Input", "Model", "SymbolicTensor", "Lambda", "Add", "Concatenate"]

#: example sizes used to infer shapes: dims that change between the two runs are dynamic (None)
_BATCH = (2, 3)
_DYNAMIC = (16, 17)


class SymbolicTensor:
    """A placeholder made by :func:`Input` or by calling a layer on placeholders.

    ``shape`` has ``None`` for dimensions that are not fixed (always the batch dimension).
    """

    __slots__ = ("shape", "dtype", "name", "_node", "_examples", "__weakref__")

    def __init__(self, shape: tuple, dtype: Any, name: Optional[str], node: Any, examples: tuple) -> None:
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.name = name
        self._node = node
        self._examples = examples

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __repr__(self) -> str:
        made = f"from {type(self._node.fn).__name__}" if self._node is not None else "input"
        label = f" {self.name!r}" if self.name else ""
        return f"<SymbolicTensor{label} shape={self.shape} dtype={self.dtype} ({made})>"

    def __bool__(self) -> bool:
        raise TypeError("a SymbolicTensor has no value; use it to build an nn.Model, then call the model")

    # operators record ``_Op`` nodes
    def __add__(self, o: Any) -> Any:
        return _record(_Op(operator.add, "add"), (self, o), {})

    def __radd__(self, o: Any) -> Any:
        return _record(_Op(operator.add, "add"), (o, self), {})

    def __sub__(self, o: Any) -> Any:
        return _record(_Op(operator.sub, "sub"), (self, o), {})

    def __rsub__(self, o: Any) -> Any:
        return _record(_Op(operator.sub, "sub"), (o, self), {})

    def __mul__(self, o: Any) -> Any:
        return _record(_Op(operator.mul, "mul"), (self, o), {})

    def __rmul__(self, o: Any) -> Any:
        return _record(_Op(operator.mul, "mul"), (o, self), {})

    def __truediv__(self, o: Any) -> Any:
        return _record(_Op(operator.truediv, "truediv"), (self, o), {})

    def __rtruediv__(self, o: Any) -> Any:
        return _record(_Op(operator.truediv, "truediv"), (o, self), {})

    def __matmul__(self, o: Any) -> Any:
        return _record(_Op(operator.matmul, "matmul"), (self, o), {})

    def __pow__(self, o: Any) -> Any:
        return _record(_Op(operator.pow, "pow"), (self, o), {})

    def __neg__(self) -> Any:
        return _record(_Op(operator.neg, "neg"), (self,), {})

    def __getitem__(self, index: Any) -> Any:
        return _record(_Op(operator.getitem, "getitem"), (self, index), {})


class _Node:
    __slots__ = ("fn", "leaves", "treedef", "outputs", "out_tree")

    def __init__(self, fn: Module, leaves: list, treedef: Any, outputs: list, out_tree: Any) -> None:
        self.fn, self.leaves, self.treedef, self.outputs, self.out_tree = fn, leaves, treedef, outputs, out_tree


class _Op(Module):
    """A parameter-free step for an operator applied to symbolic tensors."""

    def __init__(self, fn: Callable[..., Any], name: str) -> None:
        super().__init__()
        self.fn = fn
        self.op = name

    def forward(self, *args: Any) -> Any:
        return self.fn(*args)

    def extra_repr(self) -> str:
        return self.op


class Lambda(Module):
    """Wrap a function as a layer: ``nn.Lambda(lambda x: x.mean(1))(h)`` or ``nn.Lambda(f)(a, b)``."""

    def __init__(self, fn: Callable[..., Any], name: Optional[str] = None) -> None:
        super().__init__()
        if not callable(fn):
            raise TypeError("Lambda needs a callable")
        self.fn = fn
        self.name = name or getattr(fn, "__name__", "lambda")

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    def extra_repr(self) -> str:
        return self.name


class Add(Module):
    """Sum of several inputs of the same shape: ``nn.Add()([a, b, c])`` or ``nn.Add()(a, b)``."""

    def forward(self, *xs: Any) -> Tensor:
        items = list(xs[0]) if len(xs) == 1 and isinstance(xs[0], (list, tuple)) else list(xs)
        if not items:
            raise ValueError("Add needs at least one input")
        out = items[0]
        for x in items[1:]:
            out = out + x
        return out


class Concatenate(Module):
    """Join inputs along ``axis`` (default: the last): ``nn.Concatenate()([a, b])``."""

    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = int(axis)

    def forward(self, *xs: Any) -> Tensor:
        from ... import ops

        items = list(xs[0]) if len(xs) == 1 and isinstance(xs[0], (list, tuple)) else list(xs)
        return ops.concatenate(items, self.axis)

    def extra_repr(self) -> str:
        return f"axis={self.axis}"


# --------------------------------------------------------------------------- #
# symbolic calls
# --------------------------------------------------------------------------- #
def _example(shape: tuple, dtype: np.dtype, run: int, rng: np.random.Generator) -> Tensor:
    dims = tuple((_BATCH[run] if i == 0 else _DYNAMIC[run]) if d is None else d for i, d in enumerate(shape))
    if dtype.kind == "f":
        return _make(rng.standard_normal(dims).astype(dtype))
    return _make(np.zeros(dims, dtype=dtype))


def Input(shape: Any, dtype: Any = None, name: Optional[str] = None,  # noqa: N802
          batch_size: Optional[int] = None) -> SymbolicTensor:
    """A model input: ``shape`` excludes the batch dimension; use ``None`` for dynamic sizes.

    ``nn.Input(shape=(None, 64))`` is a batch of sequences of any length with 64 features;
    ``nn.Input(shape=(20,), dtype="int64")`` is a batch of 20 token ids.
    """
    dims = (shape,) if isinstance(shape, (int, np.integer)) or shape is None else tuple(shape)
    full = (batch_size,) + tuple(None if d is None else int(d) for d in dims)
    if dtype is None:
        from ...dtypes import get_default_dtype

        dtype = get_default_dtype()
    dt = np.dtype(dtype)
    rng = np.random.default_rng(0)
    _enable_symbolic_calls()
    return SymbolicTensor(full, dt, name, None, (_example(full, dt, 0, rng), _example(full, dt, 1, rng)))


def _has_symbolic(args: tuple, kwargs: dict) -> bool:
    for a in args:
        t = type(a)
        if t is SymbolicTensor:
            return True
        if (t is list or t is tuple) and any(type(x) is SymbolicTensor for x in a):
            return True
        if t is dict and any(type(x) is SymbolicTensor for x in a.values()):
            return True
    return any(type(v) is SymbolicTensor for v in kwargs.values()) if kwargs else False


def _enable_symbolic_calls() -> None:
    if _module._symbolic_hook is None:
        _module._symbolic_hook = (_has_symbolic, _record)


class _Quiet:
    """Run a module on example inputs without side effects: eval mode, no grad, RNG and signatures kept."""

    def __init__(self, fn: Any) -> None:
        self.mods = list(fn.modules()) if isinstance(fn, Module) else []

    def __enter__(self) -> "_Quiet":
        self.training = [m.__dict__.get("training", True) for m in self.mods]
        self.signatures = [m.__dict__.get("_input_signature", _MISSING) for m in self.mods]
        self.rng = RNG.generator.bit_generator.state
        for m in self.mods:
            m.__dict__["training"] = False
        self.grad = no_grad()
        self.grad.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self.grad.__exit__(*exc)
        RNG.generator.bit_generator.state = self.rng
        for m, t, s in zip(self.mods, self.training, self.signatures):
            m.__dict__["training"] = t
            if s is _MISSING:
                m.__dict__.pop("_input_signature", None)
            else:
                m.__dict__["_input_signature"] = s


_MISSING = object()


def _record(fn: Module, args: tuple, kwargs: dict) -> Any:
    """Record ``fn(*args, **kwargs)`` as a graph node; returns symbolic outputs of the same structure."""
    leaves, treedef = tree_flatten((tuple(args), dict(kwargs)))
    results = []
    for run in (0, 1):
        concrete = [x._examples[run] if type(x) is SymbolicTensor else x for x in leaves]
        a, kw = tree_unflatten(treedef, concrete)
        try:
            with _Quiet(fn):
                results.append(fn(*a, **kw))
        except Exception as e:
            shapes = [x.shape for x in leaves if type(x) is SymbolicTensor]
            raise ValueError(f"{type(fn).__name__} cannot be applied to inputs of shape "
                             f"{', '.join(map(str, shapes))}: {e}") from e
    out_a, out_tree = tree_flatten(results[0])
    out_b = tree_leaves(results[1])
    node = _Node(fn, leaves, treedef, [], out_tree)
    outputs = []
    for la, lb in zip(out_a, out_b):
        if isinstance(la, Tensor) and isinstance(lb, Tensor) and la.ndim == lb.ndim:
            shape = tuple(da if da == db else None for da, db in zip(la.shape, lb.shape))
            outputs.append(SymbolicTensor(shape, la.dtype, None, node, (la.detach(), lb.detach())))
        else:
            outputs.append(_Const(la))
    node.outputs = outputs
    return tree_unflatten(out_tree, [o.value if type(o) is _Const else o for o in outputs])


class _Const:
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
_ONE_ARG = tree_flatten(((object(),), {}))[1]  # the structure of a layer(x) call


class Model(Module):
    """A graph of layers from symbolic ``inputs`` to ``outputs`` (each a tensor, list or dict).

    Call it like the inputs were given: ``model(x)``, ``model(a, b)`` / ``model([a, b])``, or
    ``model({"a": a, "b": b})`` / ``model(a=a, b=b)``. Layers are registered as ``layers.0``,
    ``layers.1``, ... in the order they first appear, so ``state_dict()`` keys are stable.
    """

    def __init__(self, inputs: Any, outputs: Any, name: Optional[str] = None) -> None:
        super().__init__()
        in_leaves, in_tree = tree_flatten(inputs)
        out_leaves, out_tree = tree_flatten(outputs)
        for x in in_leaves:
            if type(x) is not SymbolicTensor or x._node is not None:
                raise TypeError("Model inputs must be tensors created by nn.Input()")
        for y in out_leaves:
            if type(y) is not SymbolicTensor:
                raise TypeError("Model outputs must be symbolic tensors produced from the inputs")
        if len({id(x) for x in in_leaves}) != len(in_leaves):
            raise ValueError("the same Input appears twice in inputs")
        order = _topological(out_leaves)
        slots: dict[int, int] = {}
        for x in in_leaves:
            slots[id(x)] = len(slots)
        modules: list = []
        index: dict[int, int] = {}
        steps = []
        for node in order:
            for leaf in node.leaves:
                if type(leaf) is SymbolicTensor and id(leaf) not in slots:
                    if leaf._node is None:
                        raise ValueError(f"the graph needs an input that is not in `inputs`: {leaf!r}")
                    raise AssertionError("graph order")  # pragma: no cover - _topological guarantees this
            if id(node.fn) not in index:
                index[id(node.fn)] = len(modules)
                modules.append(node.fn)
            refs = [(i, slots[id(x)]) for i, x in enumerate(node.leaves) if type(x) is SymbolicTensor]
            consts = [None if type(x) is SymbolicTensor else x for x in node.leaves]
            outs = []
            for o in node.outputs:
                if type(o) is SymbolicTensor:
                    slots[id(o)] = len(slots)
                    outs.append(slots[id(o)])
                else:
                    outs.append(None)
            # the common step, layer(x) with one symbolic input and one output, skips the generic unpacking
            fast = refs[0][1] if (len(node.leaves) == 1 and len(refs) == 1 and node.treedef == _ONE_ARG
                                  and len(outs) == 1 and outs[0] is not None) else None
            steps.append([index[id(node.fn)], consts, refs, node.treedef, outs, [], node.out_tree, fast])
        for y in out_leaves:
            if id(y) not in slots:
                raise ValueError(f"output {y!r} is not reachable from the inputs")
        # free each intermediate after its last use (outputs are kept)
        keep = {slots[id(y)] for y in out_leaves}
        last: dict[int, int] = {}
        for k, step in enumerate(steps):
            for _, s in step[2]:
                last[s] = k
        for s, k in last.items():
            if s not in keep:
                steps[k][5].append(s)
        shapes = {}
        for node in order:
            for o in node.outputs:
                if type(o) is SymbolicTensor:
                    shapes[slots[id(o)]] = o.shape
        d = self.__dict__
        d["name"] = name or "model"
        d["_n_slots"] = len(slots)
        d["_input_slots"] = [slots[id(x)] for x in in_leaves]
        d["_input_tree"] = in_tree
        d["_input_specs"] = [(x.name, x.shape, x.dtype) for x in in_leaves]
        d["_output_slots"] = [slots[id(y)] for y in out_leaves]
        d["_output_tree"] = out_tree
        d["_steps"] = [tuple(s) for s in steps]
        d["_slot_shapes"] = shapes
        self.layers = ModuleList(modules)

    # -- inputs ------------------------------------------------------------ #
    @property
    def input_shape(self) -> Any:
        return tree_unflatten(self._input_tree, [shape for _, shape, _ in self._input_specs])

    @property
    def output_shape(self) -> Any:
        shapes = [self._slot_shapes.get(s) for s in self._output_slots]
        return tree_unflatten(self._output_tree, shapes)

    def _flat_inputs(self, args: tuple, kwargs: dict) -> list:
        tree = self._input_tree
        n = len(self._input_specs)
        if kwargs:
            if args or tree.kind is not dict:
                raise TypeError("keyword inputs need a model whose inputs are a dict")
            given: Any = kwargs
        elif len(args) == 1 and (n == 1 or isinstance(args[0], (list, tuple, dict))):
            given = args[0]
        else:
            given = tuple(args)
        if n == 1 and tree.kind == "*":
            if isinstance(given, (list, tuple)) and len(given) == 1:
                given = given[0]
            flat = [given]
        elif tree.kind is dict:
            if not isinstance(given, dict):
                raise TypeError(f"this model takes a dict with keys {list(tree.aux)}")
            missing = [k for k in tree.aux if k not in given]
            if missing:
                raise KeyError(f"missing model inputs: {missing}")
            flat = tree_leaves({k: given[k] for k in tree.aux})
        else:
            if isinstance(given, dict):
                raise TypeError("this model takes positional inputs (a list), not a dict")
            flat = tree_leaves(list(given))
        if len(flat) != n:
            raise TypeError(f"this model takes {n} input(s), got {len(flat)}")
        out = []
        for x, (name, shape, dtype) in zip(flat, self._input_specs):
            t = x if isinstance(x, Tensor) else _make(np.asarray(x, dtype=dtype))
            if t.ndim != len(shape) or any(d is not None and d != s for d, s in zip(shape, t.shape)):
                label = f"input {name!r}" if name else "input"
                raise ValueError(f"{label} expects shape {shape}, got {tuple(t.shape)}")
            out.append(t)
        return out

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        env: list = [None] * self._n_slots
        for s, x in zip(self._input_slots, self._flat_inputs(args, kwargs)):
            env[s] = x
        layers = list(self.layers._modules.values())
        for li, consts, refs, treedef, outs, free, _, fast in self._steps:
            if fast is not None:
                result = layers[li](env[fast])
                env[outs[0]] = result if isinstance(result, Tensor) else tree_leaves(result)[0]
                for s in free:
                    env[s] = None
                continue
            vals = list(consts)
            for pos, s in refs:
                vals[pos] = env[s]
            a, kw = tree_unflatten(treedef, vals)
            result = layers[li](*a, **kw)
            if len(outs) == 1 and outs[0] is not None:
                env[outs[0]] = result if isinstance(result, Tensor) else tree_leaves(result)[0]
            else:
                for s, v in zip(outs, tree_leaves(result)):
                    if s is not None:
                        env[s] = v
            for s in free:
                env[s] = None
        return tree_unflatten(self._output_tree, [env[s] for s in self._output_slots])

    # -- inspection -------------------------------------------------------- #
    def summary(self, print_fn: Optional[Callable[[str], Any]] = print) -> str:
        """Layer-by-layer table: output shapes and parameter counts (shared layers counted once)."""
        layers = list(self.layers._modules.values())
        rows = [("Layer", "Output shape", "Params")]
        seen: set = set()
        for li, _, _, _, outs, _, _, _ in self._steps:
            m = layers[li]
            shapes = [str(self._slot_shapes[s]) for s in outs if s is not None]
            n = sum(p.numel() for p in m.parameters()) if li not in seen else 0
            label = f"layers.{li} ({type(m).__name__}{', ' + m.op if isinstance(m, _Op) else ''})"
            rows.append((label + (" shared" if li in seen else ""), ", ".join(shapes) or "-", f"{n:,}"))
            seen.add(li)
        widths = [max(len(r[c]) for r in rows) for c in range(3)]
        lines = [f"Model: {self.name}", "  ".join(h.ljust(w) for h, w in zip(rows[0], widths)),
                 "-" * (sum(widths) + 4)]
        lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows[1:]]
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lines += ["-" * (sum(widths) + 4), f"Total params: {total:,} (trainable {trainable:,})"]
        text = "\n".join(lines)
        if print_fn is not None:
            print_fn(text)
        return text

    def extra_repr(self) -> str:
        return f"name={self.name!r}, inputs={len(self._input_specs)}, steps={len(self._steps)}"


def _topological(outputs: list) -> list:
    """Nodes that produce ``outputs``, producers first (iterative DFS)."""
    order: list = []
    state: dict[int, int] = {}  # 1 = on the stack, 2 = done
    stack: list = [(y._node, False) for y in reversed(outputs) if y._node is not None]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            state[id(node)] = 2
            order.append(node)
            continue
        if state.get(id(node)):
            continue  # done already (or reached twice through a diamond)
        state[id(node)] = 1
        stack.append((node, True))
        for leaf in reversed(node.leaves):
            if type(leaf) is SymbolicTensor and leaf._node is not None and state.get(id(leaf._node)) != 2:
                stack.append((leaf._node, False))
    return order
