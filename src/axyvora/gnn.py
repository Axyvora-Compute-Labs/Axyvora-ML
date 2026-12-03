"""Graph neural networks: graph data, message-passing layers (GCN, GraphSAGE, GAT) and pooling.

::

    from axyvora import gnn

    g = gnn.Graph(edge_index, num_nodes=n, x=features)          # edge_index: (2, E) int (source, target)
    conv = gnn.GCNConv(16, 32)
    h = conv(g.x, g)                                             # (num_nodes, 32)
    batch = gnn.batch_graphs([g1, g2, g3])                       # disjoint union + .batch vector
    pooled = gnn.global_mean_pool(h, batch.batch, batch.num_graphs)

Layers follow the PyTorch Geometric definitions:

* :class:`GCNConv` (Kipf & Welling 2017): ``D^-1/2 (A + I) D^-1/2 X W`` — a sparse-dense product
  (:mod:`axyvora.sparse`); the normalised adjacency is computed once per graph and cached.
* :class:`SAGEConv` (Hamilton et al. 2017): ``W_root x_i + W_neigh mean_{j in N(i)} x_j``.
* :class:`GATConv` (Veličković et al. 2018): multi-head attention over neighbours with
  ``LeakyReLU(a_src . W h_j + a_dst . W h_i)`` scores and a softmax per target node.

Edges point from ``edge_index[0]`` (source) to ``edge_index[1]`` (target); messages flow to the
target. For undirected graphs pass both directions (:func:`to_undirected`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from . import ops as _ops
from . import sparse as _sp
from ._tensor import Parameter, Tensor, _make
from .nn import functional as F
from .nn import init
from .nn.modules.layers import Linear
from .nn.modules.module import Module

__all__ = ["Graph", "batch_graphs", "to_undirected", "add_self_loops", "gcn_norm", "GCNConv", "SAGEConv", "GATConv",
           "global_mean_pool", "global_add_pool", "global_max_pool", "segment_softmax", "stochastic_block_model"]


@dataclass
class Graph:
    edge_index: np.ndarray
    num_nodes: int
    x: Any = None
    y: Any = None
    edge_weight: Optional[np.ndarray] = None
    batch: Optional[np.ndarray] = None
    num_graphs: int = 1

    def __post_init__(self) -> None:
        self.edge_index = np.asarray(self.edge_index, dtype=np.int64).reshape(2, -1)
        if self.edge_index.size and (self.edge_index.min() < 0 or self.edge_index.max() >= self.num_nodes):
            raise ValueError("edge_index refers to nodes outside [0, num_nodes)")
        if self.x is not None and not isinstance(self.x, Tensor):
            self.x = _make(np.asarray(self.x, dtype=np.float32))
        self._cache: dict = {}

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def degree(self, direction: str = "in") -> np.ndarray:
        idx = self.edge_index[1] if direction == "in" else self.edge_index[0]
        return np.bincount(idx, minlength=self.num_nodes)


def to_undirected(edge_index: np.ndarray) -> np.ndarray:
    """Add reversed edges and drop duplicates."""
    e = np.concatenate([edge_index, edge_index[::-1]], axis=1)
    return np.unique(e, axis=1)


def add_self_loops(edge_index: np.ndarray, num_nodes: int, edge_weight: Optional[np.ndarray] = None,
                   fill: float = 1.0) -> tuple[np.ndarray, Optional[np.ndarray]]:
    keep = edge_index[0] != edge_index[1]
    loops = np.arange(num_nodes)
    e = np.concatenate([edge_index[:, keep], np.stack([loops, loops])], axis=1)
    if edge_weight is None:
        return e, None
    return e, np.concatenate([edge_weight[keep], np.full(num_nodes, fill, edge_weight.dtype)])


def gcn_norm(g: Graph, self_loops: bool = True, dtype: Any = np.float32) -> _sp.SparseTensor:
    """``D^-1/2 (A [+ I]) D^-1/2`` as a sparse matrix (target rows, source columns); cached on the graph."""
    key = ("gcn", self_loops, np.dtype(dtype).str)
    if key in g._cache:
        return g._cache[key]
    e, w = g.edge_index, g.edge_weight
    if self_loops:
        e, w = add_self_loops(e, g.num_nodes, w)
    w = np.ones(e.shape[1], dtype=np.float64) if w is None else w.astype(np.float64)
    deg = np.bincount(e[1], weights=w, minlength=g.num_nodes)
    dinv = np.where(deg > 0, deg ** -0.5, 0.0)
    vals = (dinv[e[1]] * w * dinv[e[0]]).astype(dtype)
    adj = _sp.coo_tensor(np.stack([e[1], e[0]]), vals, (g.num_nodes, g.num_nodes))
    g._cache[key] = adj
    return adj


def batch_graphs(graphs: Sequence[Graph]) -> Graph:
    """Disjoint union of several graphs; ``batch[i]`` is the graph of node ``i``."""
    offset, edges, xs, ys, batch, weights = 0, [], [], [], [], []
    for gi, g in enumerate(graphs):
        edges.append(g.edge_index + offset)
        batch.append(np.full(g.num_nodes, gi, dtype=np.int64))
        if g.x is not None:
            xs.append(g.x.numpy())
        if g.y is not None:
            ys.append(np.atleast_1d(np.asarray(g.y.numpy() if isinstance(g.y, Tensor) else g.y)))
        if g.edge_weight is not None:
            weights.append(g.edge_weight)
        offset += g.num_nodes
    return Graph(np.concatenate(edges, axis=1) if edges else np.zeros((2, 0), np.int64), offset,
                 x=np.concatenate(xs) if xs else None, y=np.concatenate(ys) if ys else None,
                 edge_weight=np.concatenate(weights) if len(weights) == len(graphs) and weights else None,
                 batch=np.concatenate(batch) if batch else None, num_graphs=len(graphs))


def _scatter_sum(src: Tensor, index: np.ndarray, n: int) -> Tensor:
    idx = _make(np.broadcast_to(index.reshape((-1,) + (1,) * (src.ndim - 1)), src.shape).copy())
    return _ops.scatter_add(_ops.zeros((n,) + tuple(src.shape[1:]), dtype=src.dtype), 0, idx, src)


def segment_softmax(scores: Tensor, index: np.ndarray, n: int) -> Tensor:
    """Softmax of ``scores`` (``(E, ...)``) over entries that share the same ``index`` (``(E,)``)."""
    s = scores.numpy()
    mx = np.full((n,) + s.shape[1:], -np.inf, dtype=s.dtype)
    np.maximum.at(mx, index, s)
    shifted = (scores - _make(np.where(np.isfinite(mx), mx, 0)[index])).exp()
    denom = _scatter_sum(shifted, index, n)
    return shifted / (denom[_make(index)] + 1e-16)


class GCNConv(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, self_loops: bool = True) -> None:
        super().__init__()
        self.lin = Linear(in_features, out_features, bias=False)
        self.bias = Parameter(np.zeros(out_features, np.float32)) if bias else None
        if not bias:
            self.register_parameter("bias", None)
        self.self_loops = self_loops

    def forward(self, x: Tensor, graph: Graph) -> Tensor:
        h = gcn_norm(graph, self.self_loops, x.dtype) @ self.lin(x)
        return h + self.bias if self.bias is not None else h


class SAGEConv(Module):
    def __init__(self, in_features: int, out_features: int, aggr: str = "mean", root_weight: bool = True) -> None:
        super().__init__()
        if aggr not in ("mean", "sum", "max"):
            raise ValueError("aggr must be 'mean', 'sum' or 'max'")
        self.aggr = aggr
        self.lin_neigh = Linear(in_features, out_features)
        self.lin_root = Linear(in_features, out_features, bias=False) if root_weight else None

    def forward(self, x: Tensor, graph: Graph) -> Tensor:
        src, dst = graph.edge_index
        n = graph.num_nodes
        if self.aggr == "max":
            msgs = x[_make(src)].numpy()
            out = np.full((n, x.shape[1]), -np.inf, dtype=msgs.dtype)
            np.maximum.at(out, dst, msgs)
            # gradient flows to the arg-max neighbour: gather it differentiably
            arg = np.zeros((n, x.shape[1]), dtype=np.int64)
            for j in range(x.shape[1]):  # per feature: which edge supplied the max
                order = np.lexsort((msgs[:, j], dst))
                last = np.r_[dst[order][1:] != dst[order][:-1], True]
                arg[dst[order][last], j] = src[order][last]
            has = np.bincount(dst, minlength=n) > 0
            agg = _ops.take_along_axis(x, _make(arg), axis=0) * _make(has[:, None].astype(x.dtype))
        else:
            agg = _scatter_sum(x[_make(src)], dst, n)
            if self.aggr == "mean":
                deg = np.maximum(np.bincount(dst, minlength=n), 1).astype(x.dtype)
                agg = agg / _make(deg[:, None])
        out = self.lin_neigh(agg)
        return out + self.lin_root(x) if self.lin_root is not None else out


class GATConv(Module):
    def __init__(self, in_features: int, out_features: int, heads: int = 1, concat: bool = True,
                 negative_slope: float = 0.2, self_loops: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        self.heads, self.out_features, self.concat = heads, out_features, concat
        self.negative_slope, self.self_loops, self.dropout = negative_slope, self_loops, dropout
        self.lin = Linear(in_features, heads * out_features, bias=False)
        self.att_src = Parameter(np.zeros((heads, out_features), np.float32))
        self.att_dst = Parameter(np.zeros((heads, out_features), np.float32))
        init.xavier_uniform_(self.att_src)
        init.xavier_uniform_(self.att_dst)
        self.bias = Parameter(np.zeros(heads * out_features if concat else out_features, np.float32))
        self.last_attention: Optional[np.ndarray] = None

    def forward(self, x: Tensor, graph: Graph) -> Tensor:
        e = graph.edge_index
        if self.self_loops:
            e, _ = add_self_loops(e, graph.num_nodes)
        src, dst = e
        n, H, C = graph.num_nodes, self.heads, self.out_features
        h = self.lin(x).reshape((n, H, C))
        a_src = (h * self.att_src).sum(axis=-1)  # (n, H)
        a_dst = (h * self.att_dst).sum(axis=-1)
        scores = F.leaky_relu(a_src[_make(src)] + a_dst[_make(dst)], self.negative_slope)  # (E, H)
        alpha = segment_softmax(scores, dst, n)
        self.last_attention = alpha.numpy()
        if self.dropout > 0 and self.training:
            alpha = F.dropout(alpha, self.dropout, True)
        out = _scatter_sum(h[_make(src)] * alpha.reshape((-1, H, 1)), dst, n)  # (n, H, C)
        out = out.reshape((n, H * C)) if self.concat else out.mean(axis=1)
        return out + self.bias


def global_add_pool(x: Tensor, batch: np.ndarray, num_graphs: Optional[int] = None) -> Tensor:
    return _scatter_sum(x, np.asarray(batch), int(num_graphs or (int(np.max(batch)) + 1)))


def global_mean_pool(x: Tensor, batch: np.ndarray, num_graphs: Optional[int] = None) -> Tensor:
    b = np.asarray(batch)
    n = int(num_graphs or (int(np.max(b)) + 1))
    counts = np.maximum(np.bincount(b, minlength=n), 1).astype(x.dtype)
    return global_add_pool(x, b, n) / _make(counts[:, None])


def global_max_pool(x: Tensor, batch: np.ndarray, num_graphs: Optional[int] = None) -> Tensor:
    b = np.asarray(batch)
    n = int(num_graphs or (int(np.max(b)) + 1))
    xs = x.numpy()
    rows = np.zeros((n, xs.shape[1]), dtype=np.int64)
    for j in range(xs.shape[1]):
        order = np.lexsort((xs[:, j], b))
        last = np.r_[b[order][1:] != b[order][:-1], True]
        rows[b[order][last], j] = order[last]
    return _ops.take_along_axis(x, _make(rows), axis=0)


def stochastic_block_model(sizes: Sequence[int], p_in: float, p_out: float, n_features: int = 16,
                           feature_noise: float = 1.0, seed: Optional[int] = None) -> Graph:
    """A planted-partition graph: dense within blocks, sparse between; labels = blocks.

    Node features are noisy block indicators, so the graph structure carries most of the signal.
    """
    rng = np.random.default_rng(seed)
    labels = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    n = labels.size
    p = np.where(labels[:, None] == labels[None, :], p_in, p_out)
    a = np.triu(rng.random((n, n)) < p, 1)
    e = to_undirected(np.stack(np.nonzero(a)))
    centers = rng.standard_normal((len(sizes), n_features))
    x = centers[labels] * 0.3 + feature_noise * rng.standard_normal((n, n_features))
    return Graph(e, n, x=x.astype(np.float32), y=labels.astype(np.int64))

