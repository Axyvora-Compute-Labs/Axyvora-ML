"""Graph optimisation passes for inference graphs.

All passes take and return a :class:`~axyvora.jit.graph.Graph` whose
``constants`` are concrete arrays (as in exported programs / inference
sessions) and preserve its outputs. They are numerically equivalent rewrites up
to floating-point rounding (folding BatchNorm into a convolution changes the
order of operations, so results can differ in the last bits).

* :func:`eliminate_common_subexpressions` — identical ops on identical inputs run once;
* :func:`fold_affine_into_linear` — ``Conv2d``/``Linear`` followed by per-channel
  ``Add/Sub/Mul/Div`` by constants (eval-mode BatchNorm, scaling, bias) becomes one
  ``Conv2d`` (+ bias ``Add``) / ``Linear`` with rewritten constant weights;
* :func:`fuse_normalization` — the 7–9 op LayerNorm and RMSNorm sub-graphs become
  :class:`FusedLayerNorm` / :class:`FusedRMSNorm`;
* :func:`fuse_attention` — ``MatMul(q, k^T) [* scale] [+ mask] -> Softmax -> MatMul(v)``
  becomes the fused, blocked ``Attention`` primitive;
* :func:`fuse_elementwise` — chains of element-wise ops become one
  :class:`FusedElementwise` node that reuses a single output buffer.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

import numpy as np

from ..jit.graph import Graph, encode_attr, has_sym, resolve_function
from ..jit.tracer import RANDOM_OPS, Node
from .fused_ops import UFUNC_OPS, FusedElementwise

__all__ = ["eliminate_common_subexpressions", "fold_affine_into_linear", "fuse_normalization", "fuse_attention",
           "fuse_elementwise", "PASSES", "optimize_graph"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
class _Index:
    """Producer / consumer maps of a graph (rebuilt after each rewrite)."""

    def __init__(self, g: Graph) -> None:
        self.prod: dict[int, Node] = {n.output: n for n in g.nodes}
        self.cons: dict[int, list[Node]] = {}
        for n in g.nodes:
            for i in n.inputs:
                self.cons.setdefault(i, []).append(n)
        self.outputs = set(g.outputs)

    def single_use(self, v: int) -> Optional[Node]:
        """The only consumer of ``v`` (None if it has several, none, or is a graph output)."""
        c = self.cons.get(v, [])
        return c[0] if len(c) == 1 and v not in self.outputs else None


def _next_id(g: Graph) -> Callable[[], int]:
    counter = [g.num_values()]

    def nxt() -> int:
        counter[0] += 1
        return counter[0] - 1

    return nxt


def _node(op: str, inputs: list[int], attrs: dict, out: int) -> Node:
    return Node(op, resolve_function(op), list(inputs), attrs, out)


def _const(g: Graph, v: int) -> Optional[np.ndarray]:
    c = g.constants.get(v)
    return None if c is None else np.asarray(c)


def _replace(g: Graph, remove: set[int], insert_at: int, new_nodes: list[Node]) -> None:
    """Remove nodes (by output id) and insert ``new_nodes`` where the first removed node was."""
    keep: list[Node] = []
    inserted = False
    for n in g.nodes:
        if n.output in remove:
            if not inserted and n.output == insert_at:
                keep.extend(new_nodes)
                inserted = True
            continue
        keep.append(n)
    if not inserted:
        raise RuntimeError("internal compiler error: insertion point not found")
    g.nodes = keep


def _topo_ok(g: Graph) -> bool:
    seen = set(g.inputs) | set(g.constants)
    for n in g.nodes:
        if any(i not in seen for i in n.inputs):
            return False
        seen.add(n.output)
    return all(o in seen for o in g.outputs)


# --------------------------------------------------------------------------- #
# common subexpression elimination
# --------------------------------------------------------------------------- #
def eliminate_common_subexpressions(g: Graph) -> Graph:
    alias: dict[int, int] = {}
    seen: dict[tuple, int] = {}
    keep = []
    for n in g.nodes:
        n.inputs = [alias.get(i, i) for i in n.inputs]
        if n.op in RANDOM_OPS:
            keep.append(n)
            continue
        try:
            key = (n.op, tuple(n.inputs), json.dumps(encode_attr(n.attrs), sort_keys=True))
        except TypeError:
            keep.append(n)
            continue
        if key in seen:
            alias[n.output] = seen[key]
        else:
            seen[key] = n.output
            keep.append(n)
    g.nodes = keep
    g.outputs = [alias.get(o, o) for o in g.outputs]
    return g


# --------------------------------------------------------------------------- #
# affine folding (BatchNorm into Conv2d / Linear)
# --------------------------------------------------------------------------- #
def _per_channel(c: np.ndarray, kind: str, channels: int) -> Optional[np.ndarray]:
    """Constant as a length-``channels`` vector if it broadcasts per output channel, else None."""
    if c.ndim == 0 or c.size == 1:
        return np.full(channels, c.reshape(()), dtype=c.dtype)
    if kind == "conv":
        ok = c.ndim <= 4 and c.shape[-3:] in ((channels, 1, 1),) and all(s == 1 for s in c.shape[:-3])
        return c.reshape(channels) if ok else None
    ok = c.shape[-1] == channels and all(s == 1 for s in c.shape[:-1])
    return c.reshape(channels) if ok else None


def _bounded(g: Graph, name: str):
    """Iteration guard for fixpoint loops: every rewrite removes nodes, so len(nodes)+1 rounds suffice."""
    limit = len(g.nodes) + 1
    for _ in range(limit):
        yield
    raise RuntimeError(f"internal compiler error: pass {name!r} did not converge")


def fold_affine_into_linear(g: Graph) -> Graph:
    changed = True
    rounds = _bounded(g, "fold_affine")
    while changed:
        next(rounds)
        changed = False
        idx = _Index(g)
        nxt = _next_id(g)
        for n in g.nodes:
            if n.op not in ("Conv2d", "Linear") or has_sym(n.attrs):
                continue
            w = _const(g, n.inputs[1])
            if w is None or w.dtype.kind != "f":
                continue
            kind = "conv" if n.op == "Conv2d" else "linear"
            if kind == "linear" and w.ndim != 2:
                continue
            channels = w.shape[0]
            bias = None
            if kind == "linear" and len(n.inputs) > 2:
                b0 = _const(g, n.inputs[2])
                if b0 is None:
                    continue
                bias = b0.astype(np.float64).reshape(-1)
            scale = np.ones(channels, dtype=np.float64)
            shift = np.zeros(channels, dtype=np.float64) if bias is None else bias.copy()
            chain: list[Node] = []
            cur = n.output
            while True:
                c = idx.single_use(cur)
                if c is None or c.op not in ("Add", "Sub", "Mul", "Div") or len(c.inputs) != 2:
                    break
                other = c.inputs[1] if c.inputs[0] == cur else c.inputs[0]
                if other == cur:
                    break
                const = _const(g, other)
                vec = None if const is None else _per_channel(const, kind, channels)
                if vec is None:
                    break
                vec = vec.astype(np.float64)
                first = c.inputs[0] == cur
                if c.op == "Mul":
                    scale, shift = scale * vec, shift * vec
                elif c.op == "Div" and first:
                    scale, shift = scale / vec, shift / vec
                elif c.op == "Add":
                    shift = shift + vec
                elif c.op == "Sub" and first:
                    shift = shift - vec
                elif c.op == "Sub":  # vec - y
                    scale, shift = -scale, vec - shift
                else:  # vec / y is not affine
                    break
                chain.append(c)
                cur = c.output
            if not chain or (kind == "conv" and len(chain) == 1 and chain[0].op == "Add"):
                continue  # Conv2d + one bias Add is already the folded (canonical) form
            dt = w.dtype
            shape = (channels,) + (1,) * (w.ndim - 1)
            new_w = (w.astype(np.float64) * scale.reshape(shape)).astype(dt)
            wid = nxt()
            g.constants[wid] = new_w
            final = chain[-1].output
            if kind == "linear":
                bid = nxt()
                g.constants[bid] = shift.astype(dt)
                new_nodes = [_node("Linear", [n.inputs[0], wid, bid], dict(n.attrs), final)]
            else:
                conv_out, bid = nxt(), nxt()
                g.constants[bid] = shift.astype(dt).reshape(1, channels, 1, 1)
                new_nodes = [_node("Conv2d", [n.inputs[0], wid], dict(n.attrs), conv_out),
                             _node("Add", [conv_out, bid], {}, final)]
            _replace(g, {n.output} | {c.output for c in chain}, n.output, new_nodes)
            changed = True
            break
    return g


# --------------------------------------------------------------------------- #
# normalisation fusion
# --------------------------------------------------------------------------- #
def _other(node: Node, v: int) -> Optional[int]:
    if len(node.inputs) != 2 or v not in node.inputs:
        return None
    return node.inputs[1] if node.inputs[0] == v else node.inputs[0]


def _scalar_const(g: Graph, v: Optional[int]) -> Optional[float]:
    c = None if v is None else _const(g, v)
    return float(c.reshape(())) if c is not None and c.size == 1 else None


def _affine_tail(g: Graph, idx: _Index, v: int, nodes: list[Node]) -> tuple[int, Optional[int], Optional[int]]:
    """Optional trailing ``Mul(gamma)`` / ``Add(beta)`` with constant operands."""
    gamma = beta = None
    c = idx.single_use(v)
    if c is not None and c.op == "Mul" and _other(c, v) in g.constants:
        gamma, v = _other(c, v), c.output
        nodes.append(c)
        c = idx.single_use(v)
    if c is not None and c.op == "Add" and _other(c, v) in g.constants:
        beta, v = _other(c, v), c.output
        nodes.append(c)
    return v, gamma, beta


def _match_layernorm(g: Graph, idx: _Index, mean: Node) -> Optional[tuple]:
    if mean.op != "Mean" or not mean.attrs.get("keepdims") or mean.attrs.get("axis") is None:
        return None
    x, axis = mean.inputs[0], mean.attrs["axis"]
    users = idx.cons.get(x, [])
    var = next((u for u in users if u.op == "Var" and u.attrs.get("axis") == axis and u.attrs.get("keepdims")
                and u.attrs.get("ddof", 0) == 0), None)
    sub = next((u for u in users if u.op == "Sub" and u.inputs == [x, mean.output]), None)
    if var is None or sub is None or idx.single_use(mean.output) is not sub:
        return None
    add = idx.single_use(var.output)
    if add is None or add.op != "Add":
        return None
    eps = _scalar_const(g, _other(add, var.output))
    sq = idx.single_use(add.output)
    rc = idx.single_use(sq.output) if sq is not None and sq.op == "Sqrt" else None
    if eps is None or rc is None or rc.op != "Reciprocal":
        return None
    mul = idx.single_use(rc.output)
    if mul is None or mul.op != "Mul" or set(mul.inputs) != {sub.output, rc.output} or idx.single_use(sub.output) \
            is not mul:
        return None
    nodes = [mean, var, sub, add, sq, rc, mul]
    out, gamma, beta = _affine_tail(g, idx, mul.output, nodes)
    return x, axis, eps, gamma, beta, out, nodes


def _match_rmsnorm(g: Graph, idx: _Index, sq: Node) -> Optional[tuple]:
    if sq.op != "Mul" or len(sq.inputs) != 2 or sq.inputs[0] != sq.inputs[1]:
        return None
    x = sq.inputs[0]
    mean = idx.single_use(sq.output)
    if mean is None or mean.op != "Mean" or not mean.attrs.get("keepdims") or mean.attrs.get("axis") is None:
        return None
    add = idx.single_use(mean.output)
    if add is None or add.op != "Add":
        return None
    eps = _scalar_const(g, _other(add, mean.output))
    rt = idx.single_use(add.output)
    rc = idx.single_use(rt.output) if rt is not None and rt.op == "Sqrt" else None
    if eps is None or rc is None or rc.op != "Reciprocal":
        return None
    mul = idx.single_use(rc.output)
    if mul is None or mul.op != "Mul" or set(mul.inputs) != {x, rc.output}:
        return None
    nodes = [sq, mean, add, rt, rc, mul]
    out, gamma, beta = _affine_tail(g, idx, mul.output, nodes)
    if beta is not None:  # RMSNorm has no shift; give the Add back
        nodes.pop()
        out = nodes[-1].output
    return x, mean.attrs["axis"], eps, gamma, out, nodes


def fuse_normalization(g: Graph) -> Graph:
    changed = True
    rounds = _bounded(g, "fuse_normalization")
    while changed:
        next(rounds)
        changed = False
        idx = _Index(g)
        for n in g.nodes:
            m = _match_layernorm(g, idx, n)
            if m is not None:
                x, axis, eps, gamma, beta, out, nodes = m
                ins = [x] + [v for v in (gamma, beta) if v is not None]
                new = _node("FusedLayerNorm", ins, {"axis": axis, "eps": eps, "has_gamma": gamma is not None,
                                                    "has_beta": beta is not None}, out)
                _replace(g, {k.output for k in nodes}, nodes[0].output, [new])
                changed = True
                break
            m = _match_rmsnorm(g, idx, n)
            if m is not None:
                x, axis, eps, gamma, out, nodes = m
                new = _node("FusedRMSNorm", [x] + ([gamma] if gamma is not None else []),
                            {"axis": axis, "eps": eps}, out)
                _replace(g, {k.output for k in nodes}, nodes[0].output, [new])
                changed = True
                break
    return g


# --------------------------------------------------------------------------- #
# attention fusion
# --------------------------------------------------------------------------- #
def fuse_attention(g: Graph) -> Graph:
    changed = True
    rounds = _bounded(g, "fuse_attention")
    while changed:
        next(rounds)
        changed = False
        idx = _Index(g)
        for sm in g.nodes:
            if sm.op != "Softmax":
                continue
            nodes = [sm]
            v = sm.inputs[0]
            p = idx.prod.get(v)
            mask = None
            if p is not None and p.op == "Add" and idx.single_use(p.output) is sm:
                for cand in p.inputs:
                    other = _other(p, cand)
                    if other in g.constants and idx.prod.get(cand) is not None:
                        mask, v = other, cand
                        nodes.append(p)
                        p = idx.prod.get(v)
                        break
            scale = 1.0
            if p is not None and p.op == "Mul" and idx.single_use(p.output) in nodes:
                for cand in p.inputs:
                    s = _scalar_const(g, _other(p, cand))
                    if s is not None and idx.prod.get(cand) is not None:
                        scale, v = s, cand
                        nodes.append(p)
                        p = idx.prod.get(v)
                        break
            if p is None or p.op != "MatMul" or idx.single_use(p.output) not in nodes:
                continue
            q, kt = p.inputs
            tr = idx.prod.get(kt)
            if tr is None or tr.op != "Transpose" or idx.single_use(kt) is not p or not _swaps_last_two(tr):
                continue
            rank = len(tr.attrs["axes"])  # rank of k (== rank of the scores)
            if sm.attrs.get("axis") not in (-1, rank - 1):
                continue
            pv = idx.single_use(sm.output)
            if pv is None or pv.op != "MatMul" or pv.inputs[0] != sm.output:
                continue
            nodes += [p, tr, pv]
            ins = [q, tr.inputs[0], pv.inputs[1]] + ([mask] if mask is not None else [])
            new = _node("Attention", ins, {"scale": float(scale), "causal": False}, pv.output)
            _replace(g, {k.output for k in nodes}, _first(g, nodes), [new])
            changed = True
            break
    return g


def _first(g: Graph, nodes: list[Node]) -> int:
    ids = {k.output for k in nodes}
    return next(n.output for n in g.nodes if n.output in ids)


def _swaps_last_two(tr: Node) -> bool:
    axes = tr.attrs.get("axes")
    if axes is None:
        return False
    axes = list(axes)
    n = len(axes)
    return n >= 2 and axes[:-2] == list(range(n - 2)) and axes[-2:] == [n - 1, n - 2]


# --------------------------------------------------------------------------- #
# element-wise fusion
# --------------------------------------------------------------------------- #
_FUSABLE = set(UFUNC_OPS) | {"Relu", "Sigmoid", "Silu", "Gelu", "Erf", "LeakyRelu", "Elu", "Softplus", "PowScalar",
                             "Clip", "Where"}


def fuse_elementwise(g: Graph, min_ops: int = 2) -> Graph:
    idx = _Index(g)
    group_of: dict[int, int] = {}  # node output -> group root output
    groups: dict[int, list[Node]] = {}
    for n in reversed(g.nodes):
        if n.op not in _FUSABLE or has_sym(n.attrs) or n.output in group_of:
            continue
        members = [n]
        stack = [n]
        group_of[n.output] = n.output
        while stack:
            m = stack.pop()
            for i in m.inputs:
                p = idx.prod.get(i)
                if p is None or p.op not in _FUSABLE or has_sym(p.attrs) or p.output in group_of:
                    continue
                if idx.single_use(i) is not m:
                    continue
                group_of[p.output] = n.output
                members.append(p)
                stack.append(p)
        if len(members) >= min_ops:
            groups[n.output] = members
    if not groups:
        return g
    order = {n.output: k for k, n in enumerate(g.nodes)}
    new_nodes: list[Node] = []
    emitted = set()
    for n in g.nodes:
        root = group_of.get(n.output)
        if root is None or root not in groups:
            new_nodes.append(n)
            continue
        if root in emitted:
            continue
        members = sorted(groups[root], key=lambda m: order[m.output])
        if order[n.output] != order[members[0].output]:
            continue
        local = {m.output: j for j, m in enumerate(members)}
        ext: list[int] = []
        program = []
        for m in members:
            args = []
            for i in m.inputs:
                if i in local:
                    args.append(("s", local[i]))
                else:
                    if i not in ext:
                        ext.append(i)
                    args.append(("i", ext.index(i)))
            program.append((m.op, tuple(sorted(m.attrs.items())), tuple(args)))
        new_nodes.append(Node("FusedElementwise", FusedElementwise, ext, {"program": tuple(program)}, root))
        emitted.add(root)
    # fused nodes must come after all their external inputs: place each at its last member's position
    g.nodes = _reorder(new_nodes, g)
    return g


def _reorder(nodes: list[Node], g: Graph) -> list[Node]:
    ready = set(g.inputs) | set(g.constants)
    pending = list(nodes)
    out: list[Node] = []
    while pending:
        progressed = False
        rest = []
        for n in pending:
            if all(i in ready for i in n.inputs):
                out.append(n)
                ready.add(n.output)
                progressed = True
            else:
                rest.append(n)
        if not progressed:
            raise RuntimeError("internal compiler error: cyclic graph after element-wise fusion")
        pending = rest
    return out


# --------------------------------------------------------------------------- #
# pipeline
# --------------------------------------------------------------------------- #
PASSES: dict[str, Callable[[Graph], Graph]] = {
    "cse": eliminate_common_subexpressions,
    "fold_affine": fold_affine_into_linear,
    "fuse_normalization": fuse_normalization,
    "fuse_attention": fuse_attention,
    "fuse_elementwise": fuse_elementwise,
}
DEFAULT_PASSES = ("cse", "fold_affine", "fuse_normalization", "fuse_attention", "fuse_elementwise")


def optimize_graph(g: Graph, passes: Any = DEFAULT_PASSES) -> tuple[Graph, dict[str, Any]]:
    """Run ``passes`` (names from :data:`PASSES`) then dead-code elimination; returns (graph, report)."""
    report: dict[str, Any] = {"nodes_before": len(g.nodes)}
    for name in passes:
        before = len(g.nodes)
        g = PASSES[name](g)
        if not _topo_ok(g):  # pragma: no cover - defensive
            raise RuntimeError(f"compiler pass {name!r} produced an invalid graph")
        report[name] = before - len(g.nodes)
    g.dead_code_elimination()
    report["nodes_after"] = len(g.nodes)
    report["op_counts"] = g.op_counts()
    return g, report
