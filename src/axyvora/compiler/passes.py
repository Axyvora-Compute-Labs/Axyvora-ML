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

The dtype and shape of every output stay the same too. Where that depends on the dtype or rank of a value,
a pass uses the types of the graph's inputs (``Graph.input_types``) and skips the rewrite if it cannot tell.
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


#: ops whose result has the dtype and rank of their first input, if that is floating
_LIKE_INPUT = {"Relu", "LeakyRelu", "Elu", "Gelu", "Silu", "Sigmoid", "LogSigmoid", "Softplus", "Tanh", "Neg", "Abs",
               "Exp", "Log", "Log1p", "Expm1", "Sqrt", "Reciprocal", "Sin", "Cos", "Erf", "PowScalar", "Clip",
               "Softmax", "LogSoftmax", "Cumsum", "Flip", "Pad", "Tril", "Triu", "IndexUpdate", "Copy", "Identity",
               "StopGradient", "MaxPool2d", "AvgPool2d", "FusedLayerNorm", "FusedRMSNorm"}
#: ... the dtype of their first input, but another rank
_RESHAPED = {"GetItem", "Reshape", "BroadcastTo", "Transpose", "Flatten", "Unflatten", "Squeeze", "ExpandDims", "Tile",
             "Repeat", "TakeAlongAxis", "Mean", "Var", "Sum", "Max", "Min"}
#: ... the common dtype of their inputs, and the largest rank
_JOINED = {"Add", "Sub", "Mul", "Div", "Pow", "Maximum", "Minimum", "Where", "Concatenate", "Linear", "MatMul",
           "Conv2d", "Attention"}


def _value_types(g: Graph) -> dict[int, tuple[Optional[np.dtype], Optional[int]]]:
    """``(dtype, rank)`` of every value, ``None`` where these few rules cannot tell. A pass whose rewrite is exact
    only for some dtypes or ranks leaves the graph alone when it does not know them."""
    types: dict[int, tuple] = {v: (np.asarray(c).dtype, np.ndim(c)) for v, c in g.constants.items()}
    types.update((v, (None, None)) for v in g.inputs)
    types.update(zip(g.inputs, g.input_types or ()))
    for n in g.nodes:
        dtype: Optional[np.dtype] = None
        rank: Optional[int] = None
        ins = [types[i] for i in n.inputs]
        if n.op in _LIKE_INPUT:
            dtype, rank = ins[0]
        elif n.op in _RESHAPED:
            dtype, rank = ins[0]
            size = n.attrs.get("shape" if n.op in ("Reshape", "BroadcastTo") else "axes")
            if size is not None:
                rank = len(size)
            elif n.op != "Transpose" and not n.attrs.get("keepdims"):
                rank = None
        elif n.op in _JOINED:
            if n.op == "Where":  # its first input is the condition
                ins = ins[1:]
            dtypes, ranks = {d for d, _ in ins}, [r for _, r in ins]
            if None not in dtypes and (len(dtypes) == 1 or 0 not in ranks):
                dtype = np.result_type(*dtypes)  # NumPy 1 and 2 promote a 0-d array of another dtype differently
            if n.op == "Linear":
                del ranks[1]  # the weight's two axes are not the result's
            if None not in ranks and (n.op != "MatMul" or min(ranks) > 1):
                rank = max(ranks)
        elif n.op in ("Cast", "CastNoGrad"):
            dtype, rank = np.dtype(n.attrs["dtype"]), ins[0][1]
        types[n.output] = (dtype if dtype is not None and dtype.kind == "f" else None, rank)
    return types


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
    if kind == "conv" and c.ndim > 4:
        return None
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
        types = _value_types(g)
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
            rank = 1
            if kind == "linear" and len(n.inputs) > 2:
                b0 = _const(g, n.inputs[2])
                if b0 is None:
                    continue
                if b0.size not in (1, channels) or np.result_type(w.dtype, b0.dtype) != w.dtype:
                    continue
                rank = b0.ndim
                bias = np.broadcast_to(b0.astype(np.float64).reshape(-1), (channels,))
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
                if vec is None or np.result_type(w.dtype, const.dtype) != w.dtype:
                    break  # a wider constant would widen the result, which the folded weights do not
                vec = vec.astype(np.float64)
                first = c.inputs[0] == cur
                if c.op == "Mul":
                    scale, shift = scale * vec, shift * vec
                elif c.op == "Div" and first:
                    if not np.all(vec):
                        break  # y / 0 is infinite, but infinite weights give NaN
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
                rank = max(rank, const.ndim)
                cur = c.output
            if not chain or (kind == "conv" and len(chain) == 1 and chain[0].op == "Add"):
                continue  # Conv2d + one bias Add is already the folded (canonical) form
            dt = w.dtype
            shape = (channels,) + (1,) * (w.ndim - 1)
            with np.errstate(over="ignore", invalid="ignore"):
                new_w = (w.astype(np.float64) * scale.reshape(shape)).astype(dt)
                new_b = shift.astype(dt)
            if not (np.isfinite(new_w).all() and np.isfinite(new_b).all()):
                continue  # out of the dtype's range: the ops one by one may still be finite
            wid = nxt()
            g.constants[wid] = new_w
            final = chain[-1].output
            if kind == "linear":
                bid = nxt()
                # a constant with more axes than the layer's output adds them to the result: then the bias does it
                extra = 0 if rank <= (types[n.output][1] or 1) else rank - 1
                g.constants[bid] = new_b.reshape((1,) * extra + (channels,))
                new_nodes = [_node("Linear", [n.inputs[0], wid, bid], dict(n.attrs), final)]
            else:
                conv_out, bid = nxt(), nxt()
                g.constants[bid] = new_b.reshape(1, channels, 1, 1)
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


def _scalar_const(g: Graph, v: Optional[int], like: Optional[np.dtype]) -> Optional[float]:
    """The value of a scalar constant that does not change the dtype (``like``, None if unknown) or rank of what
    it is combined with."""
    c = None if v is None else _const(g, v)
    if c is None or c.size != 1 or c.ndim > 1 or like is None or np.result_type(c.dtype, like) != like:
        return None
    return float(c.reshape(()))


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


def _match_layernorm(g: Graph, idx: _Index, types: dict, mean: Node) -> Optional[tuple]:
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
    eps = _scalar_const(g, _other(add, var.output), types[x][0])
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


def _match_rmsnorm(g: Graph, idx: _Index, types: dict, sq: Node) -> Optional[tuple]:
    if sq.op != "Mul" or len(sq.inputs) != 2 or sq.inputs[0] != sq.inputs[1]:
        return None
    x = sq.inputs[0]
    mean = idx.single_use(sq.output)
    if mean is None or mean.op != "Mean" or not mean.attrs.get("keepdims") or mean.attrs.get("axis") is None:
        return None
    add = idx.single_use(mean.output)
    if add is None or add.op != "Add":
        return None
    eps = _scalar_const(g, _other(add, mean.output), types[x][0])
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
    types = _value_types(g)
    while changed:
        next(rounds)
        changed = False
        idx = _Index(g)
        for n in g.nodes:
            m = _match_layernorm(g, idx, types, n)
            if m is not None:
                x, axis, eps, gamma, beta, out, nodes = m
                ins = [x] + [v for v in (gamma, beta) if v is not None]
                new = _node("FusedLayerNorm", ins, {"axis": axis, "eps": eps, "has_gamma": gamma is not None,
                                                    "has_beta": beta is not None}, out)
                _replace(g, {k.output for k in nodes}, nodes[0].output, [new])
                changed = True
                break
            m = _match_rmsnorm(g, idx, types, n)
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
    types = _value_types(g)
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
                    s = _scalar_const(g, _other(p, cand), types[cand][0])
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
            pv = idx.single_use(sm.output)
            if pv is None or pv.op != "MatMul" or pv.inputs[0] != sm.output:
                continue
            # The fused op's result has the dtype of q, k and v, and it always normalises over the last axis: a
            # wider mask, integer operands or a softmax over another axis are not this pattern.
            dtype, rank = types[p.output]
            if dtype is None or rank is None or types[pv.inputs[1]][0] is None or min(
                    types[v][1] or 0 for v in (q, kt, pv.inputs[1])) < 2:
                continue
            if mask is not None:
                m = np.asarray(g.constants[mask])
                if m.ndim > rank or m.dtype.kind != "f" or np.result_type(m.dtype, dtype) != dtype \
                        or np.isneginf(m).all(axis=-1).any():  # nothing to attend to: NaN, but not in the fused op
                    continue
            if sm.attrs.get("axis") not in (-1, rank - 1):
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
