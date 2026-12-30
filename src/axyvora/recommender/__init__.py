"""Recommender systems and tabular ML (``ax.recommender``).

* **Large sparse embeddings** — :class:`SparseEmbedding` / :class:`EmbeddingBag` never build a
  dense gradient for the table: backward records only the rows used in the batch, and
  :class:`SparseSGD`, :class:`SparseAdagrad` and :class:`SparseAdam` (lazy Adam, as
  ``torch.optim.SparseAdam``) update only those rows. Memory and time per step scale with
  the batch, not with the table size.
* **Feature columns** — numeric (standardised / min-max), categorical (vocabulary + OOV
  buckets), hashed, bucketized and crossed columns, fitted on training data by
  :class:`FeatureSpace` and turned into model inputs by :class:`DenseFeatures`.
* **Models** — :class:`MatrixFactorization` (rating prediction), :class:`FactorizationMachine`
  (CTR-style prediction over categorical fields), :class:`TwoTower` (retrieval with
  in-batch softmax).
* **Evaluation** — precision/recall/NDCG/MAP/hit-rate/MRR at k, top-k recommendation with
  seen items excluded, leave-last-out splits and negative sampling.
"""

from __future__ import annotations

import math
import zlib
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from .. import ops as _ops
from .._state import is_grad_enabled
from .._tensor import Function, Parameter, Tensor, _make
from ..nn import functional as F
from ..nn import init
from ..nn.modules.layers import Linear
from ..nn.modules.module import Module, ModuleList
from ..ops._helpers import check_rows

__all__ = ["SparseEmbedding", "EmbeddingBag", "SparseSGD", "SparseAdagrad", "SparseAdam", "sparse_modules",
           "dense_parameters", "NumericColumn", "CategoricalColumn", "HashedColumn", "BucketizedColumn",
           "CrossedColumn", "FeatureSpace", "DenseFeatures", "MatrixFactorization", "FactorizationMachine",
           "TwoTower", "precision_at_k", "recall_at_k", "ndcg_at_k", "average_precision_at_k", "hit_rate_at_k",
           "mrr", "ranking_report", "recommend_top_k", "leave_last_out", "sample_negatives"]


# --------------------------------------------------------------------------- #
# sparse embeddings
# --------------------------------------------------------------------------- #
class _SparseLookup(Function):
    """``weight[ids]`` whose backward sends ``(ids, grad rows)`` to the owning module instead of a dense grad."""

    @staticmethod
    def forward(ctx, ids, weight, sink):
        check_rows(ids, len(weight))  # also in jit and exported graphs, which do not run SparseEmbedding.forward
        return weight[ids]

    @staticmethod
    def backward(ctx, g):
        ids, _ = ctx.inputs
        ctx.attrs["sink"]._record(ids.data, g.data)
        return None, None


class SparseEmbedding(Module):
    """Embedding table with sparse gradients (see module docstring).

    The table is ``self.weight`` (a Parameter, so it is saved / loaded / exported like
    any weight); use a sparse optimizer for it and a dense one for everything else.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, std: float = 0.01, dtype: Any = np.float32) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim = int(num_embeddings), int(embedding_dim)
        self.weight = Parameter(np.zeros((num_embeddings, embedding_dim), dtype=dtype))
        if std > 0:
            init.normal_(self.weight, 0.0, std)
        self._pending: list[tuple[np.ndarray, np.ndarray]] = []

    def _record(self, ids: np.ndarray, rows: np.ndarray) -> None:
        self._pending.append((np.asarray(ids).reshape(-1), np.asarray(rows).reshape(-1, self.embedding_dim)))

    def sparse_grad(self) -> tuple[np.ndarray, np.ndarray]:
        """Coalesced ``(unique row ids, summed gradient rows)`` of everything recorded since the last reset."""
        if not self._pending:
            return np.zeros(0, np.int64), np.zeros((0, self.embedding_dim), self.weight.dtype)
        ids = np.concatenate([i for i, _ in self._pending])
        rows = np.concatenate([r for _, r in self._pending])
        uniq, inv = np.unique(ids, return_inverse=True)
        out = np.zeros((len(uniq), self.embedding_dim), dtype=rows.dtype)
        np.add.at(out, inv, rows)
        return uniq, out

    def zero_sparse_grad(self) -> None:
        self._pending = []

    def forward(self, ids: Any) -> Tensor:
        if not isinstance(ids, Tensor):
            arr = np.asarray(ids)
            ids = _make(arr if arr.size else arr.astype(np.int64))  # (an empty list is a float array)
        if ids.dtype.kind not in "iu":
            raise TypeError(f"embedding ids must be integers, got {ids.dtype}")
        if ids.data.size and (ids.data.min() < 0 or ids.data.max() >= self.num_embeddings):
            raise IndexError(f"ids must be in [0, {self.num_embeddings})")
        w = self.weight
        if is_grad_enabled() and w.requires_grad and isinstance(w, Parameter):
            return _SparseLookup.apply(ids, w, sink=self)
        # No gradient to record (inference, export), or the table was passed in as a plain tensor
        # (func.functional_call, so ax.grad wants its gradient back): the ordinary embedding op.
        return F.embedding(ids, w)

    def extra_repr(self) -> str:
        return f"{self.num_embeddings}, {self.embedding_dim}, sparse=True"


class EmbeddingBag(Module):
    """Pooled (sum / mean / max) embeddings of variable-length id lists.

    ``forward(ids, mask=None)``: ``ids`` is ``(batch, bag)``; ``mask`` (same shape, 1 = present)
    marks padding. A bag with nothing present gives zeros. Uses a :class:`SparseEmbedding` table
    (``self.table``)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, mode: str = "mean", std: float = 0.01) -> None:
        super().__init__()
        if mode not in ("sum", "mean", "max"):
            raise ValueError("mode must be 'sum', 'mean' or 'max'")
        self.mode = mode
        self.table = SparseEmbedding(num_embeddings, embedding_dim, std)

    def forward(self, ids: Any, mask: Any = None) -> Tensor:
        e = self.table(ids)  # (B, L, D)
        if mask is None:
            if self.mode == "sum" or e.shape[1] == 0:  # an empty bag is a zero vector in every mode
                return e.sum(axis=1)
            return e.mean(axis=1) if self.mode == "mean" else e.max(axis=1)
        m = _ops.as_tensor(mask).astype(e.dtype)  # tensor ops only, so a mask can be a model input in an export
        if m.ndim != 2 or m.shape[1] != e.shape[1]:
            raise ValueError(f"mask must have the shape of ids, {e.shape[:2]}, got {m.shape}")
        m = m[..., None]
        if self.mode == "max":
            if e.shape[1] == 0:
                return e.sum(axis=1)
            top = _ops.where(m > 0, e, float(np.finfo(e.dtype).min)).max(axis=1)
            return _ops.where(m.max(axis=1) > 0, top, 0.0)  # nothing present: zeros, as for sum and mean
        s = (e * m).sum(axis=1)
        return s if self.mode == "sum" else s / _ops.maximum(m.sum(axis=1), 1.0)


def sparse_modules(model: Module) -> list[SparseEmbedding]:
    return [m for m in model.modules() if isinstance(m, SparseEmbedding)]


def dense_parameters(model: Module) -> list[Parameter]:
    """Parameters that are not sparse embedding tables (for the dense optimizer)."""
    sparse = {id(m.weight) for m in sparse_modules(model)}
    return [p for p in model.parameters() if id(p) not in sparse]


class _SparseOptimizer:
    def __init__(self, tables: Iterable[SparseEmbedding], lr: float) -> None:
        self.tables = list(tables.modules() if isinstance(tables, Module) else tables)
        self.tables = [t for t in self.tables if isinstance(t, SparseEmbedding)]
        if not self.tables:
            raise ValueError("no SparseEmbedding tables to optimise")
        self.lr = float(lr)
        self.state: dict[int, dict] = {}

    def zero_grad(self) -> None:
        for t in self.tables:
            t.zero_sparse_grad()

    def step(self) -> None:
        for t in self.tables:
            ids, g = t.sparse_grad()
            if len(ids):
                self._update(t, ids, g.astype(t.weight.dtype), self.state.setdefault(id(t), {}))
            t.zero_sparse_grad()

    def _update(self, t: SparseEmbedding, ids: np.ndarray, g: np.ndarray, state: dict) -> None:
        raise NotImplementedError


class SparseSGD(_SparseOptimizer):
    def _update(self, t: SparseEmbedding, ids: np.ndarray, g: np.ndarray, state: dict) -> None:
        t.weight.data[ids] -= self.lr * g


class SparseAdagrad(_SparseOptimizer):
    def __init__(self, tables: Iterable[SparseEmbedding], lr: float = 0.05, eps: float = 1e-10) -> None:
        super().__init__(tables, lr)
        self.eps = eps

    def _update(self, t: SparseEmbedding, ids: np.ndarray, g: np.ndarray, state: dict) -> None:
        acc = state.setdefault("sum", np.zeros_like(t.weight.data))
        acc[ids] += g * g
        t.weight.data[ids] -= self.lr * g / (np.sqrt(acc[ids]) + self.eps)


class SparseAdam(_SparseOptimizer):
    """Lazy Adam: moments and parameters of a row change only when the row receives a gradient
    (same semantics as ``torch.optim.SparseAdam``)."""

    def __init__(self, tables: Iterable[SparseEmbedding], lr: float = 1e-3, betas: tuple = (0.9, 0.999),
                 eps: float = 1e-8) -> None:
        super().__init__(tables, lr)
        self.betas, self.eps = betas, eps

    def _update(self, t: SparseEmbedding, ids: np.ndarray, g: np.ndarray, state: dict) -> None:
        b1, b2 = self.betas
        m = state.setdefault("m", np.zeros_like(t.weight.data))
        v = state.setdefault("v", np.zeros_like(t.weight.data))
        state["step"] = state.get("step", 0) + 1
        k = state["step"]
        m[ids] = b1 * m[ids] + (1 - b1) * g
        v[ids] = b2 * v[ids] + (1 - b2) * g * g
        step_size = self.lr * math.sqrt(1 - b2 ** k) / (1 - b1 ** k)
        t.weight.data[ids] -= step_size * m[ids] / (np.sqrt(v[ids]) + self.eps)


# --------------------------------------------------------------------------- #
# feature columns
# --------------------------------------------------------------------------- #
def _stable_hash(value: Any) -> int:
    return zlib.crc32(str(value).encode("utf-8"))


class NumericColumn:
    def __init__(self, name: str, normalize: Optional[str] = "standard", fill_value: float = 0.0) -> None:
        if normalize not in (None, "standard", "minmax"):
            raise ValueError("normalize must be None, 'standard' or 'minmax'")
        self.name, self.normalize, self.fill_value = name, normalize, fill_value
        self.a, self.b = 0.0, 1.0
        self.width = 1

    def _values(self, data: dict) -> np.ndarray:
        v = np.asarray(data[self.name], dtype=np.float64).reshape(-1)
        return np.where(np.isnan(v), self.fill_value, v)

    def fit(self, data: dict) -> "NumericColumn":
        v = self._values(data)
        if self.normalize == "standard":
            self.a, self.b = float(v.mean()), float(v.std()) or 1.0
        elif self.normalize == "minmax":
            self.a, self.b = float(v.min()), float(v.max() - v.min()) or 1.0
        return self

    def transform(self, data: dict) -> np.ndarray:
        return ((self._values(data) - self.a) / self.b).astype(np.float32)[:, None]


class CategoricalColumn:
    """Vocabulary from training data (values seen ``min_count`` times); unseen values go to
    ``num_oov`` hashed out-of-vocabulary buckets. Output: int64 ids in ``[0, cardinality)``."""

    def __init__(self, name: str, num_oov: int = 1, min_count: int = 1, embedding_dim: Optional[int] = None) -> None:
        if num_oov < 1:
            raise ValueError("num_oov must be >= 1")
        self.name, self.num_oov, self.min_count, self.embedding_dim = name, num_oov, min_count, embedding_dim
        self.vocab: dict[Any, int] = {}

    @property
    def cardinality(self) -> int:
        return len(self.vocab) + self.num_oov

    def fit(self, data: dict) -> "CategoricalColumn":
        vals, counts = np.unique(np.asarray(data[self.name]).astype(str), return_counts=True)
        self.vocab = {v: i for i, v in enumerate(sorted(v for v, c in zip(vals, counts) if c >= self.min_count))}
        return self

    def transform(self, data: dict) -> np.ndarray:
        base = len(self.vocab)
        return np.array([self.vocab.get(v, base + _stable_hash(v) % self.num_oov)
                         for v in np.asarray(data[self.name]).astype(str)], dtype=np.int64)


class HashedColumn:
    """``crc32(value) % num_buckets`` — no vocabulary, stable across processes and runs."""

    def __init__(self, name: str, num_buckets: int, embedding_dim: Optional[int] = None) -> None:
        self.name, self.cardinality, self.embedding_dim = name, int(num_buckets), embedding_dim

    def fit(self, data: dict) -> "HashedColumn":
        return self

    def transform(self, data: dict) -> np.ndarray:
        return np.array([_stable_hash(v) % self.cardinality for v in np.asarray(data[self.name]).astype(str)],
                        dtype=np.int64)


class BucketizedColumn:
    """Numeric value -> bucket id. ``boundaries`` explicit, or ``num_buckets`` quantiles fitted on data."""

    def __init__(self, name: str, boundaries: Optional[Sequence[float]] = None, num_buckets: int = 10,
                 embedding_dim: Optional[int] = None) -> None:
        self.name, self.embedding_dim = name, embedding_dim
        self.boundaries = None if boundaries is None else np.asarray(sorted(boundaries), dtype=np.float64)
        self.num_buckets = num_buckets

    @property
    def cardinality(self) -> int:
        return len(self.boundaries) + 1

    def fit(self, data: dict) -> "BucketizedColumn":
        if self.boundaries is None:
            v = np.asarray(data[self.name], dtype=np.float64)
            self.boundaries = np.unique(np.quantile(v, np.linspace(0, 1, self.num_buckets + 1)[1:-1]))
        return self

    def transform(self, data: dict) -> np.ndarray:
        return np.searchsorted(self.boundaries, np.asarray(data[self.name], dtype=np.float64), side="right") \
            .astype(np.int64)


class CrossedColumn:
    """Hashed feature cross of several columns (e.g. ``country x device``)."""

    def __init__(self, names: Sequence[str], num_buckets: int, embedding_dim: Optional[int] = None) -> None:
        self.names, self.cardinality, self.embedding_dim = list(names), int(num_buckets), embedding_dim
        self.name = "_x_".join(self.names)

    def fit(self, data: dict) -> "CrossedColumn":
        return self

    def transform(self, data: dict) -> np.ndarray:
        cols = [np.asarray(data[n]).astype(str) for n in self.names]
        return np.array([_stable_hash("\x1f".join(vals)) % self.cardinality for vals in zip(*cols)], dtype=np.int64)


class FeatureSpace:
    """Fit columns on training data; ``transform`` returns ``{"numeric": (n, k) float32, column: ids}``."""

    def __init__(self, columns: Sequence[Any]) -> None:
        self.columns = list(columns)
        names = [c.name for c in self.columns]
        if len(set(names)) != len(names):
            raise ValueError("column names must be unique")

    @property
    def numeric(self) -> list[NumericColumn]:
        return [c for c in self.columns if isinstance(c, NumericColumn)]

    @property
    def categorical(self) -> list[Any]:
        return [c for c in self.columns if not isinstance(c, NumericColumn)]

    def fit(self, data: dict) -> "FeatureSpace":
        for c in self.columns:
            needed = c.names if isinstance(c, CrossedColumn) else [c.name]
            missing = [n for n in needed if n not in data]
            if missing:
                raise KeyError(f"training data lacks columns {missing}")
            c.fit(data)
        return self

    def transform(self, data: dict) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if self.numeric:
            out["numeric"] = np.concatenate([c.transform(data) for c in self.numeric], axis=1)
        for c in self.categorical:
            out[c.name] = c.transform(data)
        return out


class DenseFeatures(Module):
    """Concatenate numeric features and one (sparse) embedding per categorical column."""

    def __init__(self, space: FeatureSpace, default_dim: int = 8) -> None:
        super().__init__()
        self.space = space
        self.names = [c.name for c in space.categorical]
        self.embeddings = ModuleList([SparseEmbedding(c.cardinality, c.embedding_dim or default_dim, std=0.05)
                                      for c in space.categorical])
        self.output_dim = len(space.numeric) + sum(e.embedding_dim for e in self.embeddings)

    def forward(self, features: dict) -> Tensor:
        parts = []
        if "numeric" in features:
            parts.append(_ops.as_tensor(features["numeric"]))
        for name, emb in zip(self.names, self.embeddings):
            parts.append(emb(features[name]))
        return _ops.concatenate(parts, axis=-1)


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
class MatrixFactorization(Module):
    """``r(u, i) = mu + b_u + b_i + <p_u, q_i>`` with sparse user / item tables."""

    def __init__(self, num_users: int, num_items: int, dim: int = 32, global_mean: float = 0.0) -> None:
        super().__init__()
        self.users, self.items = SparseEmbedding(num_users, dim, 0.1), SparseEmbedding(num_items, dim, 0.1)
        self.user_bias, self.item_bias = SparseEmbedding(num_users, 1, 0.0), SparseEmbedding(num_items, 1, 0.0)
        self.global_mean = float(global_mean)

    def forward(self, users: Any, items: Any) -> Tensor:
        dot = (self.users(users) * self.items(items)).sum(axis=-1)
        return dot + self.user_bias(users)[..., 0] + self.item_bias(items)[..., 0] + self.global_mean

    def score_all(self, users: Any) -> np.ndarray:
        """Scores of every item for each user: ``(len(users), num_items)``."""
        u = np.asarray(users, dtype=np.int64)
        p = self.users.weight.numpy()[u]
        return p @ self.items.weight.numpy().T + self.user_bias.weight.numpy()[u] + \
            self.item_bias.weight.numpy()[:, 0][None] + self.global_mean


class FactorizationMachine(Module):
    """Second-order factorization machine (Rendle, 2010) over categorical fields.

    Input: ``(batch, fields)`` global feature ids (offset each field by the cardinalities of
    the previous ones — :meth:`offsets`). Pairwise interactions are computed in O(fields x dim)
    with ``0.5 * ((sum v)^2 - sum v^2)``. Output: logits ``(batch,)``."""

    def __init__(self, cardinalities: Sequence[int], dim: int = 16) -> None:
        super().__init__()
        self.cardinalities = [int(c) for c in cardinalities]
        total = sum(self.cardinalities)
        self.v = SparseEmbedding(total, dim, std=0.05)
        self.w = SparseEmbedding(total, 1, std=0.0)
        self.bias = Parameter(np.zeros(1, np.float32))

    def offsets(self, field_ids: Any) -> np.ndarray:
        ids = np.asarray(field_ids, dtype=np.int64)
        return ids + np.concatenate([[0], np.cumsum(self.cardinalities)[:-1]])[None]

    def forward(self, ids: Any) -> Tensor:
        v = self.v(ids)  # (B, F, D)
        s = v.sum(axis=1)
        pair = 0.5 * (s * s - (v * v).sum(axis=1)).sum(axis=-1)
        return self.w(ids)[..., 0].sum(axis=-1) + pair + self.bias


class TwoTower(Module):
    """Dual-encoder retrieval model: ``score(u, i) = <f(u), g(i)> / temperature``.

    Each tower embeds an id (sparse) and applies an MLP; :meth:`in_batch_loss` treats the
    other items of the batch as negatives (sampled softmax)."""

    def __init__(self, num_users: int, num_items: int, dim: int = 32, hidden: int = 64,
                 temperature: float = 0.1) -> None:
        super().__init__()
        self.user_emb, self.item_emb = SparseEmbedding(num_users, dim, 0.1), SparseEmbedding(num_items, dim, 0.1)
        self.user_mlp = ModuleList([Linear(dim, hidden), Linear(hidden, dim)])
        self.item_mlp = ModuleList([Linear(dim, hidden), Linear(hidden, dim)])
        self.temperature = float(temperature)

    @staticmethod
    def _tower(x: Tensor, mlp: ModuleList) -> Tensor:
        h = mlp[1](F.relu(mlp[0](x)))
        return h / _ops.maximum(_ops.norm(h, axis=-1, keepdims=True), 1e-6)

    def user_vectors(self, users: Any) -> Tensor:
        return self._tower(self.user_emb(users), self.user_mlp)

    def item_vectors(self, items: Any) -> Tensor:
        return self._tower(self.item_emb(items), self.item_mlp)

    def forward(self, users: Any, items: Any) -> Tensor:
        return (self.user_vectors(users) * self.item_vectors(items)).sum(axis=-1) / self.temperature

    def in_batch_loss(self, users: Any, items: Any) -> Tensor:
        u, i = self.user_vectors(users), self.item_vectors(items)
        logits = (u @ i.swapaxes(0, 1)) / self.temperature
        return F.cross_entropy(logits, _make(np.arange(logits.shape[0])))

    def score_all(self, users: Any) -> np.ndarray:
        from .._state import no_grad

        with no_grad():
            u = self.user_vectors(np.asarray(users, dtype=np.int64)).numpy()
            items = self.item_vectors(np.arange(self.item_emb.num_embeddings)).numpy()
        return u @ items.T / self.temperature


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def _check(recommended: Sequence, relevant: Iterable, k: int) -> tuple[list, set]:
    if k < 1:
        raise ValueError("k must be >= 1")
    return list(recommended)[:k], set(relevant)


def precision_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float:
    rec, rel = _check(recommended, relevant, k)
    return sum(1 for r in rec if r in rel) / k


def recall_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float:
    rec, rel = _check(recommended, relevant, k)
    return sum(1 for r in rec if r in rel) / len(rel) if rel else 0.0


def hit_rate_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float:
    rec, rel = _check(recommended, relevant, k)
    return float(any(r in rel for r in rec))


def ndcg_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float:
    """Binary-relevance NDCG@k with ``log2(rank + 1)`` discounts."""
    rec, rel = _check(recommended, relevant, k)
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rec) if r in rel)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def average_precision_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float:
    rec, rel = _check(recommended, relevant, k)
    hits, total = 0, 0.0
    for i, r in enumerate(rec):
        if r in rel:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(rel), k) if rel else 0.0


def mrr(recommended: Sequence, relevant: Iterable) -> float:
    rel = set(relevant)
    for i, r in enumerate(recommended):
        if r in rel:
            return 1.0 / (i + 1)
    return 0.0


def recommend_top_k(scores: np.ndarray, k: int, exclude: Optional[Sequence[Iterable[int]]] = None) -> np.ndarray:
    """Top-``k`` item ids per row of ``scores`` (``(users, items)``), skipping each user's ``exclude`` items."""
    s = np.array(scores, dtype=np.float64, copy=True)
    if exclude is not None:
        for row, items in enumerate(exclude):
            idx = list(items)
            if idx:
                s[row, idx] = -np.inf
    k = min(k, s.shape[1])
    top = np.argpartition(-s, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(s, top, axis=1), axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1)


def ranking_report(recommendations: Sequence[Sequence[int]], relevant: Sequence[Iterable[int]], k: int) -> dict:
    """Mean ranking metrics at ``k`` over users."""
    fns = {"precision": precision_at_k, "recall": recall_at_k, "ndcg": ndcg_at_k, "map": average_precision_at_k,
           "hit_rate": hit_rate_at_k}
    out = {f"{n}@{k}": float(np.mean([f(r, rel, k) for r, rel in zip(recommendations, relevant)]))
           for n, f in fns.items()}
    out["mrr"] = float(np.mean([mrr(r, rel) for r, rel in zip(recommendations, relevant)]))
    return out


def leave_last_out(users: Any, items: Any, timestamps: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Boolean ``(train_mask, test_mask)``: each user's latest interaction (by ``timestamps``, else by
    position) is held out for testing; users with one interaction stay in training."""
    u = np.asarray(users)
    t = np.arange(len(u)) if timestamps is None else np.asarray(timestamps)
    test = np.zeros(len(u), dtype=bool)
    order = np.lexsort((t, u))
    last = np.r_[u[order][1:] != u[order][:-1], True]
    counts = np.bincount(np.unique(u, return_inverse=True)[1])
    multi = counts[np.unique(u[order], return_inverse=True)[1]] > 1
    test[order[last & multi]] = True
    return ~test, test


def sample_negatives(users: Any, positives: dict, num_items: int, n_per_user: int = 1,
                     seed: Optional[int] = None) -> np.ndarray:
    """For every user in ``users``, ``n_per_user`` random item ids the user has not interacted with."""
    rng = np.random.default_rng(seed)
    out = np.empty((len(users), n_per_user), dtype=np.int64)
    for row, u in enumerate(np.asarray(users)):
        seen = positives.get(int(u), set())
        if len(seen) >= num_items:
            raise ValueError(f"user {u} has interacted with every item")
        for j in range(n_per_user):
            cand = int(rng.integers(num_items))
            while cand in seen:
                cand = int(rng.integers(num_items))
            out[row, j] = cand
    return out
