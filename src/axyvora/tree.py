"""Pytrees: nested containers of tensors (``list``, ``tuple``, ``dict``, namedtuples, ...).

Function transforms (:func:`axyvora.grad`, :func:`axyvora.vmap`, :func:`axyvora.jit`)
and functional optimizers accept arbitrary pytrees of tensors, exactly like JAX.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable, Hashable, Iterable, Optional

__all__ = [
    "TreeDef", "tree_flatten", "tree_unflatten", "tree_map", "tree_leaves", "tree_structure",
    "tree_reduce", "register_pytree_node", "tree_transpose",
]

_REGISTRY: dict[type, tuple[Callable, Callable]] = {}


def register_pytree_node(
    cls: type,
    flatten: Callable[[Any], tuple[Iterable[Any], Hashable]],
    unflatten: Callable[[Hashable, list], Any],
) -> None:
    """Register a container type: ``flatten(node) -> (children, aux)``, ``unflatten(aux, children)``."""
    _REGISTRY[cls] = (flatten, unflatten)


class TreeDef:
    """Immutable, hashable description of a pytree's structure."""

    __slots__ = ("kind", "aux", "children", "num_leaves", "_hash")

    def __init__(self, kind: Any, aux: Any = None, children: tuple = ()) -> None:
        self.kind = kind
        self.aux = aux
        self.children = children
        if kind == "*":
            self.num_leaves = 1
        else:
            self.num_leaves = sum(c.num_leaves for c in children)
        self._hash = hash((kind if isinstance(kind, str) else id(kind), aux, children))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TreeDef):
            return NotImplemented
        return self.kind == other.kind and self.aux == other.aux and self.children == other.children

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        if self.kind == "*":
            return "*"
        if self.kind is None:
            return "None"
        name = getattr(self.kind, "__name__", str(self.kind))
        inner = ", ".join(repr(c) for c in self.children)
        if self.kind in (dict, OrderedDict):
            inner = ", ".join(f"{k!r}: {c!r}" for k, c in zip(self.aux, self.children))
        return f"{name}({inner})"

    def unflatten(self, leaves: Iterable[Any]) -> Any:
        return tree_unflatten(self, leaves)


LEAF = TreeDef("*")
NONE = TreeDef(None)


def _is_namedtuple(x: Any) -> bool:
    return isinstance(x, tuple) and hasattr(x, "_fields")


def _flatten(node: Any, leaves: list, is_leaf: Optional[Callable[[Any], bool]]) -> TreeDef:
    if is_leaf is not None and is_leaf(node):
        leaves.append(node)
        return LEAF
    if node is None:
        return NONE
    t = type(node)
    if t is list or t is tuple:
        return TreeDef(t, None, tuple(_flatten(c, leaves, is_leaf) for c in node))
    if t is dict or t is OrderedDict:
        keys = tuple(node.keys())
        return TreeDef(t, keys, tuple(_flatten(node[k], leaves, is_leaf) for k in keys))
    if _is_namedtuple(node):
        return TreeDef(t, None, tuple(_flatten(c, leaves, is_leaf) for c in node))
    reg = _REGISTRY.get(t)
    if reg is not None:
        children, aux = reg[0](node)
        return TreeDef(t, aux, tuple(_flatten(c, leaves, is_leaf) for c in children))
    leaves.append(node)
    return LEAF


def tree_flatten(tree: Any, is_leaf: Optional[Callable[[Any], bool]] = None) -> tuple[list, TreeDef]:
    """Return ``(leaves, treedef)``."""
    leaves: list = []
    treedef = _flatten(tree, leaves, is_leaf)
    return leaves, treedef


def _unflatten(td: TreeDef, it: Any) -> Any:
    if td.kind == "*":
        return next(it)
    if td.kind is None:
        return None
    children = [_unflatten(c, it) for c in td.children]
    k = td.kind
    if k is list:
        return children
    if k is tuple:
        return tuple(children)
    if k is dict or k is OrderedDict:
        return k(zip(td.aux, children))
    if isinstance(k, type) and issubclass(k, tuple) and hasattr(k, "_fields"):
        return k(*children)
    return _REGISTRY[k][1](td.aux, children)


def tree_unflatten(treedef: TreeDef, leaves: Iterable[Any]) -> Any:
    it = iter(leaves)
    out = _unflatten(treedef, it)
    return out


def tree_leaves(tree: Any, is_leaf: Optional[Callable[[Any], bool]] = None) -> list:
    return tree_flatten(tree, is_leaf)[0]


def tree_structure(tree: Any, is_leaf: Optional[Callable[[Any], bool]] = None) -> TreeDef:
    return tree_flatten(tree, is_leaf)[1]


def tree_map(f: Callable[..., Any], tree: Any, *rest: Any, is_leaf: Optional[Callable[[Any], bool]] = None) -> Any:
    """Apply ``f`` leaf-wise to one or more trees with the same structure."""
    leaves, td = tree_flatten(tree, is_leaf)
    others = []
    for r in rest:
        rl, rtd = tree_flatten(r, is_leaf)
        if rtd != td:
            raise ValueError(f"tree structures do not match: {td} vs {rtd}")
        others.append(rl)
    return tree_unflatten(td, [f(*xs) for xs in zip(leaves, *others)])


def tree_reduce(f: Callable[[Any, Any], Any], tree: Any, initializer: Any = None) -> Any:
    leaves = tree_leaves(tree)
    if initializer is None:
        if not leaves:
            raise TypeError("tree_reduce of empty tree with no initializer")
        acc, leaves = leaves[0], leaves[1:]
    else:
        acc = initializer
    for leaf in leaves:
        acc = f(acc, leaf)
    return acc


def tree_transpose(outer: TreeDef, inner: TreeDef, tree: Any) -> Any:
    """Turn a tree of ``outer`` structure whose leaves are ``inner`` trees inside out."""
    flat = tree_leaves(tree)
    n_in = inner.num_leaves
    groups = [flat[i * n_in:(i + 1) * n_in] for i in range(outer.num_leaves)]
    columns = [tree_unflatten(outer, [g[j] for g in groups]) for j in range(n_in)]
    return tree_unflatten(inner, columns)
