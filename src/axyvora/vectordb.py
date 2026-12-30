"""Vector database: exact and approximate nearest-neighbour indexes with metadata, filters and persistence.

::

    from axyvora import vectordb

    store = vectordb.VectorStore(dim=384, metric="cosine", index="hnsw")     # or "flat", "ivf"
    store.add(vectors, ids=["a", "b", ...], metadata=[{"lang": "en"}, ...])
    hits = store.search(query, k=5, where={"lang": "en"})                   # [(id, score, metadata), ...]
    store.delete(["b"])
    store.save("index_dir"); store = vectordb.VectorStore.load("index_dir")

Indexes:

* :class:`FlatIndex` — exact search (blocked matrix products + ``argpartition``). The baseline.
* :class:`IVFIndex` — inverted file (Jégou et al. 2011): k-means partitions; a query scans the
  ``nprobe`` nearest partitions. Fast to build, recall controlled by ``nprobe``.
* :class:`HNSWIndex` — hierarchical navigable small-world graph (Malkov & Yashunin 2018), pure
  Python/NumPy: excellent recall/latency trade-off, slow to *build* in Python (tens of seconds
  for 10^5 vectors); ``ef_search`` trades recall for speed.

``metric``: ``"cosine"`` (vectors normalised; score = cosine similarity), ``"ip"`` (inner
product) or ``"l2"`` (score = negative squared distance). Higher scores are better for all.
Filters (``where``) match metadata equality (values may be lists = "any of"), or pass a
callable ``f(metadata) -> bool``. Every index returns ``k`` hits when at least ``k`` vectors match: the
approximate ones widen the search, up to an exact scan, when a filter leaves too few.

A store may be searched and changed from several threads. Deleted vectors are dropped from memory once
they outnumber the live ones (for ``"hnsw"`` this rebuilds the graph). ``save`` replaces the files
atomically and nothing is pickled: ids and metadata have to be JSON values. ``index.npz`` holds the
whole store; ``store.json`` repeats the ids and metadata for people and for older versions.
"""

from __future__ import annotations

import copy
import heapq
import json
import os
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, Sequence, Union

import numpy as np

from .serialization import _atomic_write

__all__ = ["FlatIndex", "IVFIndex", "HNSWIndex", "VectorStore", "recall_at_k", "kmeans"]


def _prep(x: Any, metric: str, dim: int, what: str = "vectors") -> np.ndarray:
    """``x`` as finite float32 rows of length ``dim``, normalised for the cosine metric."""
    v = np.asarray(x, dtype=np.float32)
    if v.ndim == 1:
        v = v[None] if v.size else v.reshape(0, dim)
    if v.ndim != 2 or v.shape[1] != dim:
        raise ValueError(f"expected {what} of dimension {dim}, got an array of shape {np.shape(x)}")
    if not np.isfinite(v).all():
        bad = np.flatnonzero(~np.isfinite(v).all(1))
        raise ValueError(f"{what} contain NaN or infinite values (rows {bad[:5].tolist()})")
    if metric == "cosine":
        with np.errstate(over="ignore"):
            norm = np.linalg.norm(v, axis=1, keepdims=True)
        if norm.size and not (norm.min() > 1e-15 and norm.max() < 1e18):  # the squares left float32's range
            peak = np.abs(v).max(1, keepdims=True)
            v = v / np.where(peak > 0, peak, 1)
            norm = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        v = v / norm
    elif v.size and np.abs(v).max() > 1e18 / dim ** 0.5:
        raise ValueError(f"{what} are too large for the {metric!r} metric in float32; scale them down")
    return v


def _scores(q: np.ndarray, x: np.ndarray, metric: str) -> np.ndarray:
    if metric == "l2" and len(x):  # around the mean: far from the origin the squares cancel in float32
        c = x.mean(0)
        q, x = q - c, x - c
        return 2 * (q @ x.T) - (x * x).sum(1)[None, :] - (q * q).sum(1)[:, None]
    return q @ x.T


def _row_scores(q: np.ndarray, x: np.ndarray, metric: str) -> np.ndarray:
    """Scores of one query against the rows of ``x``, a copy that may be overwritten; ``l2`` from the differences,
    so without cancellation."""
    if metric == "l2":
        x -= q
        return -np.einsum("ij,ij->i", x, x)
    return x @ q


def _topk(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` best columns of every row, best first; equal scores in column order."""
    n = scores.shape[1]
    k = min(k, n)
    if k <= 0:
        return np.zeros((scores.shape[0], 0), np.int64), np.zeros((scores.shape[0], 0), scores.dtype)
    rows, neg = np.arange(len(scores))[:, None], -scores
    idx = np.argpartition(neg, min(k, n - 1), axis=1)[:, :k + 1]
    part = neg[rows, idx]
    if k < n:
        cut = part[:, k]  # the best score that is left out
        idx, part = idx[:, :k], part[:, :k]
        tie = part.max(1) == cut
        if tie.any():  # argpartition takes any of the columns that tie for the last places: take the first
            for r in np.flatnonzero(tie & (cut < np.inf)):
                better = idx[r][part[r] < cut[r]]
                idx[r] = np.concatenate([better, np.flatnonzero(neg[r] == cut[r])[:k - len(better)]])
                part[r] = neg[r, idx[r]]
    order = np.lexsort((idx, part), axis=1)
    return idx[rows, order], -part[rows, order]


def _search_rows(q: np.ndarray, x: np.ndarray, x_sq: np.ndarray, metric: str, k: int,
                 mask: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` best rows of ``x`` for every query, and their scores. ``x_sq``: the squared norms of the rows."""
    sc = q @ x.T
    if metric == "l2":
        q_sq = np.einsum("ij,ij->i", q, q)
        sc *= 2
        sc -= x_sq
        sc -= q_sq[:, None]
    if mask is not None:
        sc = np.where(mask[None], sc, -np.inf)
    if metric != "l2":
        return _topk(sc, k)
    # Far from the origin these squares cancel. So the best rows are scored again from their differences.
    idx, val = _topk(sc, k + 1)
    out_i, diff = idx[:, :k], x[idx[:, :k]] - q[:, None]
    exact = np.where(val[:, :k] > -np.inf, np.einsum("ijk,ijk->ij", diff, diff), np.inf)
    order = np.lexsort((out_i, exact), axis=1)
    row = np.arange(len(q))[:, None]
    out_i, out_s = out_i[row, order], -exact[row, order]
    if 0 < k < idx.shape[1]:
        # `sc` is off by up to half of `err`. Where that may have decided which rows are the k best, all rows in
        # question are scored again.
        err = 2 * (x.shape[1] + 4) * np.finfo(np.float32).eps * (x_sq.max() + q_sq)
        for r in np.flatnonzero((val[:, k] >= val[:, k - 1] - err) & (val[:, k] > -np.inf)):
            cand = np.flatnonzero(sc[r] >= val[r, k - 1] - err[r])
            i, v = _topk(_row_scores(q[r], x[cand], "l2")[None], k)
            out_i[r], out_s[r] = cand[i[0]], v[0]
    return out_i, out_s


def _nearest(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """The closest centroid of every row; in blocks, because all scores at once can take many gigabytes."""
    step = max(1, (1 << 24) // len(centroids))
    parts = [_scores(x[s:s + step], centroids, "l2").argmax(1) for s in range(0, len(x), step)]
    return np.concatenate(parts) if parts else np.zeros(0, np.int64)


def kmeans(x: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> np.ndarray:
    """Lloyd's k-means with k-means++ seeding; returns the centroids."""
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0 or k < 1:
        raise ValueError(f"kmeans needs at least one vector and k >= 1, got {n} vectors and k={k}")
    k = min(k, n)
    sample = x[rng.choice(n, size=min(n, max(k * 64, 1000)), replace=False)]
    cent = [sample[rng.integers(len(sample))]]
    d2 = ((sample - cent[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        c = sample[rng.choice(len(sample), p=p)]
        cent.append(c)
        d2 = np.minimum(d2, ((sample - c) ** 2).sum(1))
    c = np.stack(cent).astype(np.float32)
    for _ in range(iters):
        assign = _nearest(x, c)
        new = np.zeros_like(c)
        np.add.at(new, assign, x)
        counts = np.bincount(assign, minlength=k)
        empty = counts == 0
        new[~empty] /= counts[~empty, None]
        new[empty] = x[rng.integers(0, n, empty.sum())]
        if np.allclose(new, c, atol=1e-6):
            c = new
            break
        c = new
    return c


def _check_k(k: int) -> int:
    if k < 0:
        raise ValueError(f"k must not be negative, got {k}")
    return int(k)


class FlatIndex:
    def __init__(self, dim: int, metric: str = "cosine") -> None:
        if metric not in ("cosine", "ip", "l2"):
            raise ValueError("metric must be 'cosine', 'ip' or 'l2'")
        if dim < 1:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim, self.metric = int(dim), metric
        self._set(np.zeros((0, self.dim), np.float32))

    def _set(self, vectors: np.ndarray) -> None:
        self.vectors, self._sq = vectors, np.einsum("ij,ij->i", vectors, vectors)
        self._buf, self._sq_buf = self.vectors, self._sq

    def __len__(self) -> int:
        return len(self.vectors)

    def add(self, x: Any) -> None:
        self._append(_prep(x, self.metric, self.dim))

    def _append(self, v: np.ndarray) -> None:
        n, m = len(self.vectors), len(self.vectors) + len(v)
        if m > len(self._buf):  # spare room, so that adding one by one does not copy everything each time
            size = max(m, n + n // 2)
            buf, sq = np.empty((size, self.dim), np.float32), np.empty(size, np.float32)
            buf[:n], sq[:n] = self.vectors, self._sq
            self._buf, self._sq_buf = buf, sq
        self._buf[n:m], self._sq_buf[n:m] = v, np.einsum("ij,ij->i", v, v)
        self.vectors, self._sq = self._buf[:m], self._sq_buf[:m]

    def search(self, q: Any, k: int, mask: Optional[np.ndarray] = None, block: int = 65536) -> tuple:
        q, k = _prep(q, self.metric, self.dim, "queries"), _check_k(k)
        step = max(1, min(1024, (1 << 24) // (max(k, 1) * self.dim)))
        if len(q) > step:  # bounds the memory of the scores and of the differences
            parts = [FlatIndex.search(self, q[s:s + step], k, mask, block) for s in range(0, len(q), step)]
            return np.concatenate([i for i, _ in parts]), np.concatenate([s for _, s in parts])
        best_i = np.zeros((len(q), 0), np.int64)
        best_s = np.zeros((len(q), 0), np.float32)
        for s in range(0, len(self.vectors), block):
            i, v = _search_rows(q, self.vectors[s:s + block], self._sq[s:s + block], self.metric, k,
                                None if mask is None else mask[s:s + block])
            if len(self.vectors) <= block:
                return i, v
            best_i, best_s = np.concatenate([best_i, i + s], 1), np.concatenate([best_s, v], 1)
            j, best_s = _topk(best_s, k)
            best_i = np.take_along_axis(best_i, j, 1)
        return best_i, best_s

    def _keep(self, rows: np.ndarray) -> None:
        """Drop every vector that is not in ``rows``."""
        self._set(self.vectors[rows])

    def state(self) -> dict:
        return {"vectors": self.vectors}

    def load_state(self, s: dict) -> None:
        if s["vectors"].ndim != 2 or s["vectors"].shape[1] != self.dim:
            raise ValueError(f"vectors of shape {s['vectors'].shape} in an index of dimension {self.dim}")
        self._set(s["vectors"])


class IVFIndex(FlatIndex):
    def __init__(self, dim: int, metric: str = "cosine", nlist: int = 100, nprobe: int = 8,
                 train_size: int = 50_000, seed: int = 0) -> None:
        super().__init__(dim, metric)
        if min(nlist, nprobe, train_size) < 1:
            raise ValueError("nlist, nprobe and train_size must be positive")
        self.nlist, self.nprobe, self.train_size, self.seed = int(nlist), int(nprobe), int(train_size), seed
        self.centroids: Optional[np.ndarray] = None
        self._set_assign(np.zeros(0, np.int64))

    def _set_assign(self, assign: np.ndarray) -> None:
        self.assign = assign
        self._lists: Optional[list[np.ndarray]] = None  # rows per centroid, built by the next search

    def _fit(self, v: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        sample = v[rng.choice(len(v), size=min(len(v), self.train_size), replace=False)]
        return kmeans(sample, self.nlist, seed=self.seed)

    def train(self, x: Any) -> None:
        centroids = self._fit(_prep(x, self.metric, self.dim))
        assign = _nearest(self.vectors, centroids)
        self.centroids = centroids
        self._set_assign(assign)

    def add(self, x: Any) -> None:
        v = _prep(x, self.metric, self.dim)
        if not len(v):
            return
        known = 0 if self.centroids is None else len(self.centroids)
        if known < self.nlist and len(self) + len(v) >= 2 * known:
            # No centroids yet, or fewer than asked for because the first vectors were too few to train on.
            everything = np.concatenate([self.vectors, v])
            centroids = self._fit(everything)
            assign = _nearest(everything, centroids)
        else:
            centroids, assign = self.centroids, np.concatenate([self.assign, _nearest(v, self.centroids)])
        self._append(v)  # nothing has changed until here, so an interrupted training leaves the index as it was
        self.centroids = centroids
        self._set_assign(assign)

    def search(self, q: Any, k: int, mask: Optional[np.ndarray] = None, block: int = 0) -> tuple:
        q, k = _prep(q, self.metric, self.dim, "queries"), _check_k(k)
        out_i = np.full((len(q), k), -1, np.int64)
        out_s = np.full((len(q), k), -np.inf, np.float32)
        if not len(self):
            return out_i, out_s
        lists = self._lists
        if lists is None:
            order = np.argsort(self.assign, kind="stable")
            ends = np.cumsum(np.bincount(self.assign, minlength=len(self.centroids)))
            self._lists = lists = np.split(order, ends[:-1])

        def candidates(probe: np.ndarray) -> np.ndarray:
            rows = np.concatenate([lists[c] for c in probe])
            return rows if mask is None else rows[mask[rows]]

        # The largest inner products are where the centroid's is large, not where the centroid is close.
        near = _scores(q, self.centroids, "ip" if self.metric == "ip" else "l2")
        probes = _topk(near, self.nprobe)[0]
        for r in range(len(q)):
            rows, n = candidates(probes[r]), self.nprobe
            while len(rows) < k and n < len(self.centroids):  # small partitions or a selective filter
                n *= 2
                rows = candidates(_topk(near[r:r + 1], n)[0][0])
            i, s = _search_rows(q[r:r + 1], self.vectors.take(rows, 0), self._sq[rows], self.metric, k)
            out_i[r, :i.shape[1]], out_s[r, :i.shape[1]] = rows[i[0]], s[0]
        return out_i, out_s

    def _keep(self, rows: np.ndarray) -> None:
        super()._keep(rows)
        self._set_assign(self.assign[rows])

    def state(self) -> dict:
        s = {"vectors": self.vectors, "assign": self.assign}
        return s if self.centroids is None else {**s, "centroids": self.centroids}

    def load_state(self, s: dict) -> None:
        super().load_state(s)
        self.centroids = s.get("centroids")
        n = 0 if self.centroids is None else len(self.centroids)
        if len(s["assign"]) != len(self) or (len(self) and not 0 <= s["assign"].min() <= s["assign"].max() < n):
            raise ValueError("the partitions do not match the vectors")
        self._set_assign(s["assign"])


class HNSWIndex(FlatIndex):
    def __init__(self, dim: int, metric: str = "cosine", M: int = 16, ef_construction: int = 100,  # noqa: N803
                 ef_search: int = 64, seed: int = 0) -> None:
        super().__init__(dim, metric)
        if M < 2 or ef_construction < 1 or ef_search < 1:
            raise ValueError("M must be at least 2, ef_construction and ef_search at least 1")
        self.M, self.M0, self.ef_construction, self.ef_search = M, 2 * M, ef_construction, ef_search
        self.mult, self.seed = 1 / np.log(M), seed
        self._clear()

    def _clear(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.levels: list[int] = []
        self.graph: list[dict[int, list[int]]] = []  # per level: node -> neighbours
        self.entry = -1

    def _dist(self, q: np.ndarray, ids: Sequence[int]) -> np.ndarray:
        """Distance = negative score (smaller is closer)."""
        return -_row_scores(q, self.vectors.take(ids, 0), self.metric)

    def _search_layer(self, q: np.ndarray, entries: list[int], ef: int, level: int) -> list[tuple[float, int]]:
        g = self.graph[level]
        d0 = self._dist(q, entries)
        visited = set(entries)
        cand = [(float(d), e) for d, e in zip(d0, entries)]
        heapq.heapify(cand)
        best = [(-float(d), e) for d, e in zip(d0, entries)]  # max-heap of the current ef nearest
        heapq.heapify(best)
        while cand:
            d, c = heapq.heappop(cand)
            if d > -best[0][0] and len(best) >= ef:
                break
            nbrs = [n for n in g.get(c, ()) if n not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            dn = self._dist(q, nbrs)
            for dd, n in zip(dn, nbrs):
                dd = float(dd)
                if len(best) < ef or dd < -best[0][0]:
                    heapq.heappush(cand, (dd, n))
                    heapq.heappush(best, (-dd, n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, n) for d, n in best)

    def _select(self, q: np.ndarray, cands: list[tuple[float, int]], m: int) -> list[int]:
        """Neighbour-selection heuristic: keep a candidate only if it is closer to q than to every kept one."""
        keep: list[int] = []
        for d, c in cands:
            if len(keep) >= m:
                break
            if not keep or (self._dist(self.vectors[c], keep) > d).all():
                keep.append(c)
        if len(keep) < m:  # fill up with the nearest remaining ones
            for _, c in cands:
                if c not in keep:
                    keep.append(c)
                    if len(keep) >= m:
                        break
        return keep

    def add(self, x: Any) -> None:
        start, entry = len(self), self.entry
        FlatIndex.add(self, x)
        try:
            for i in range(start, len(self)):
                self._insert(i)
        except BaseException:  # e.g. Ctrl-C during a long build: take the new vectors out again
            self.vectors, self._sq, self.entry = self.vectors[:start], self._sq[:start], entry
            del self.levels[start:]
            self.graph = [{n: [m for m in ms if m < start] for n, ms in g.items() if n < start} for g in self.graph]
            raise

    def _insert(self, i: int) -> None:
        level = int(-np.log(max(self.rng.random(), 1e-12)) * self.mult)
        self.levels.append(level)
        while len(self.graph) <= level:
            self.graph.append({})
        for lv in range(level + 1):
            self.graph[lv][i] = []
        if self.entry < 0:
            self.entry = i
            return
        q = self.vectors[i]
        ep = [self.entry]
        top = self.levels[self.entry]
        for lv in range(top, level, -1):
            ep = [self._search_layer(q, ep, 1, lv)[0][1]]
        for lv in range(min(level, top), -1, -1):
            cands = self._search_layer(q, ep, self.ef_construction, lv)
            m = self.M0 if lv == 0 else self.M
            nbrs = self._select(q, cands, self.M)
            self.graph[lv][i] = nbrs
            for n in nbrs:  # bidirectional links, pruned back to m
                lst = self.graph[lv][n]
                lst.append(i)
                if len(lst) > m:
                    dn = self._dist(self.vectors[n], lst)
                    self.graph[lv][n] = self._select(self.vectors[n], sorted(zip(dn.tolist(), lst)), m)
            ep = [c for _, c in cands]
        if level > top:
            self.entry = i

    def search(self, q: Any, k: int, mask: Optional[np.ndarray] = None, block: int = 0) -> tuple:
        q, k = _prep(q, self.metric, self.dim, "queries"), _check_k(k)
        out_i = np.full((len(q), k), -1, np.int64)
        out_s = np.full((len(q), k), -np.inf, np.float32)
        if self.entry < 0 or k == 0:
            return out_i, out_s
        ef = max(self.ef_search, k) * (1 if mask is None else 4)
        matches = len(self) if mask is None else int(np.count_nonzero(mask))
        want = min(k, matches)
        rare = ef * matches < 2 * k * len(self)  # the ef nearest vectors would hold too few matches
        for r in range(len(q)):
            res: list[tuple[float, int]] = []
            if not rare:
                ep = [self.entry]
                for lv in range(self.levels[self.entry], 0, -1):
                    ep = [self._search_layer(q[r], ep, 1, lv)[0][1]]
                res = self._search_layer(q[r], ep, ef, 0)
                res = [(d, n) for d, n in res if mask is None or mask[n]][:k]
            if len(res) < want:  # a selective filter, or vectors the graph does not reach: exact scan
                i, s = FlatIndex.search(self, q[r], want, mask)
                out_i[r, :want], out_s[r, :want] = i[0], s[0]
                continue
            out_i[r, :len(res)] = [n for _, n in res]
            out_s[r, :len(res)] = [-d for d, _ in res]
        return out_i, out_s

    def _keep(self, rows: np.ndarray) -> None:
        super()._keep(rows)
        self._clear()
        for i in range(len(self)):
            self._insert(i)

    def state(self) -> dict:
        edges = [(lv, n, m) for lv, g in enumerate(self.graph) for n, ms in g.items() for m in ms]
        nodes = [(lv, n) for lv, g in enumerate(self.graph) for n in g]
        return {"vectors": self.vectors, "levels": np.asarray(self.levels, np.int64),
                "edges": np.asarray(edges, np.int64).reshape(-1, 3),
                "nodes": np.asarray(nodes, np.int64).reshape(-1, 2), "entry": np.asarray(self.entry)}

    def load_state(self, s: dict) -> None:
        FlatIndex.load_state(self, s)
        n, nodes = len(self), np.concatenate([s["nodes"][:, 1], s["edges"][:, 1], s["edges"][:, 2]])
        inside = not nodes.size or 0 <= nodes.min() <= nodes.max() < n
        if len(s["levels"]) != n or not -1 <= int(s["entry"]) < n or not inside:
            raise ValueError("the graph does not match the vectors")
        self._clear()
        self.rng.random(n)  # one draw per vector: adding goes on as if the index had never been saved
        self.levels = s["levels"].tolist()
        self.entry = int(s["entry"])
        self.graph = [{} for _ in range((max(self.levels) + 1) if self.levels else 0)]
        for lv, n in s["nodes"]:
            self.graph[lv][int(n)] = []
        for lv, n, m in s["edges"]:
            self.graph[lv][int(n)].append(int(m))


_INDEXES = {"flat": FlatIndex, "ivf": IVFIndex, "hnsw": HNSWIndex}


class _ReadWriteLock:
    """Many readers or one writer. A waiting writer goes before new readers; reads may nest in a thread."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = self._waiting = 0
        self._writing = False
        self._depth = threading.local()

    @contextmanager
    def read(self) -> Iterator[None]:
        depth = getattr(self._depth, "n", 0)
        if depth == 0:
            with self._cond:
                while self._writing or self._waiting:
                    self._cond.wait()
                self._readers += 1
        self._depth.n = depth + 1
        try:
            yield
        finally:
            self._depth.n = depth
            if depth == 0:
                with self._cond:
                    self._readers -= 1
                    if self._waiting and not self._readers:
                        self._cond.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        if getattr(self._depth, "n", 0):
            raise RuntimeError("a filter function must not change the store that it filters")
        with self._cond:
            self._waiting += 1
            try:
                while self._writing or self._readers:
                    self._cond.wait()
                self._writing = True
            finally:
                self._waiting -= 1
                if not self._writing:  # interrupted: the readers behind this writer can go on
                    self._cond.notify_all()
        try:
            yield
        finally:
            with self._cond:
                self._writing = False
                self._cond.notify_all()


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"a {type(x).__name__} ({x!r:.60}) cannot be saved: ids and metadata have to be JSON values")


def _id_list(ids: Any) -> list:
    """Ids as plain Python values; one string is one id, not a sequence of characters."""
    ids = [ids] if isinstance(ids, (str, bytes)) else ids
    return [i.item() if isinstance(i, np.generic) else i for i in ids]


def _saved_id(i: Any) -> Any:
    return tuple(_saved_id(j) for j in i) if isinstance(i, list) else i  # JSON has no tuples


class VectorStore:
    """Vectors + ids + metadata over one index (see module docstring)."""

    def __init__(self, dim: int, metric: str = "cosine", index: str = "flat", **index_kwargs: Any) -> None:
        if index not in _INDEXES:
            raise ValueError(f"index must be one of {sorted(_INDEXES)}")
        self.dim, self.metric, self.index_type, self.index_kwargs = dim, metric, index, index_kwargs
        self.index = _INDEXES[index](dim, metric, **index_kwargs)
        self.ids: list[Any] = []
        self.metadata: list[dict] = []
        self.alive = np.zeros(0, dtype=bool)
        self._pos: dict[Any, int] = {}
        self._next = 0  # the first automatic id to try: the number of vectors ever added
        self._lock = _ReadWriteLock()

    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "_lock"}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lock = _ReadWriteLock()

    def __len__(self) -> int:
        return int(self.alive.sum())

    def add(self, vectors: Any, ids: Optional[Sequence[Any]] = None, metadata: Optional[Sequence[dict]] = None) -> list:
        """Add vectors and return their ids (numbers when ``ids`` is not given). On an error nothing is added."""
        v = np.asarray(vectors, dtype=np.float32)
        n = 0 if v.size == 0 else 1 if v.ndim < 2 else len(v)
        given = None if ids is None else _id_list(ids)
        if given is not None and len(given) != n:
            raise ValueError(f"ids and vectors differ in length: {len(given)} and {n}")
        meta = [dict(m) for m in metadata] if metadata is not None else [{} for _ in range(n)]
        if len(meta) != n:
            raise ValueError(f"metadata and vectors differ in length: {len(meta)} and {n}")
        with self._lock.write():
            new = self._auto_ids(n) if given is None else given
            if len(set(new)) != n:
                raise ValueError("the same id appears more than once in ids")
            dup = [i for i in new if i in self._pos and self.alive[self._pos[i]]]
            if dup:
                raise ValueError(f"ids already present: {dup[:5]} (delete them first)")
            self.index.add(v)
            self._pos.update(zip(new, range(len(self.ids), len(self.ids) + n)))
            self.ids.extend(new)
            self.metadata.extend(meta)
            self.alive = np.concatenate([self.alive, np.ones(n, dtype=bool)])
            self._next += n
        return new

    def _auto_ids(self, n: int) -> list:
        out: list[int] = []
        i = self._next
        while len(out) < n:
            if i not in self._pos:
                out.append(i)
            i += 1
        return out

    def delete(self, ids: Sequence[Any]) -> int:
        """Delete by id; unknown ids are ignored. Returns how many were deleted."""
        n = 0
        with self._lock.write():
            for i in _id_list(ids):
                p = self._pos.get(i)
                if p is not None and self.alive[p]:
                    self.alive[p] = False
                    n += 1
            if n and len(self.ids) - len(self) > max(1000, len(self)):
                self._compact()
        return n

    def _compact(self) -> None:
        rows = np.flatnonzero(self.alive)
        index = copy.copy(self.index)  # _keep replaces its arrays, so an interrupted rebuild changes nothing
        index._keep(rows)
        self.index = index
        self.ids, self.metadata = [self.ids[r] for r in rows], [self.metadata[r] for r in rows]
        self.alive = np.ones(len(rows), dtype=bool)
        self._pos = {i: p for p, i in enumerate(self.ids)}

    def _mask(self, where: Union[dict, Callable, None]) -> np.ndarray:
        if where is None:
            return self.alive
        if callable(where):
            match = where
        else:
            def match(m: dict) -> bool:
                for k, v in where.items():
                    if isinstance(v, (list, tuple, set, frozenset)):
                        if not any(m.get(k) == x for x in v):
                            return False
                    elif m.get(k) != v:
                        return False
                return True

        return np.fromiter((a and bool(match(m)) for a, m in zip(self.alive.tolist(), self.metadata)),
                           dtype=bool, count=len(self.metadata))

    def search(self, query: Any, k: int = 5, where: Union[dict, Callable, None] = None) -> Any:
        """Top-``k`` ``(id, score, metadata)`` per query (a list for one query, a list of lists for many)."""
        q = np.asarray(query, dtype=np.float32)
        if q.ndim == 1:
            q = q[None]
        with self._lock.read():
            mask = self._mask(where)
            idx, sc = self.index.search(q, min(k, len(mask)), mask=None if mask.all() else mask)
            out = [[(self.ids[i], float(s), self.metadata[i]) for i, s in zip(ri, rs) if i >= 0 and np.isfinite(s)]
                   for ri, rs in zip(idx, sc)]
        return out[0] if np.ndim(query) == 1 else out

    def save(self, path: str) -> None:
        with self._lock.read():
            text = json.dumps({"dim": self.dim, "metric": self.metric, "index": self.index_type,
                               "index_kwargs": self.index_kwargs, "next_id": self._next, "ids": self.ids,
                               "metadata": self.metadata}, default=_jsonable).encode("utf-8")
            # index.npz alone is the store, so a crash between the two files cannot mix two versions.
            _atomic_write(os.path.join(path, "index.npz"),
                          lambda f: np.savez(f, store=np.frombuffer(text, np.uint8), alive=self.alive,
                                             **self.index.state()))
            _atomic_write(os.path.join(path, "store.json"), text)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        try:
            with np.load(os.path.join(path, "index.npz"), allow_pickle=False) as z:
                state = {k: z[k] for k in z.files}
            if "store" in state:
                meta = json.loads(state.pop("store").tobytes())
            else:  # written by version 0.3 or older
                with open(os.path.join(path, "store.json"), encoding="utf-8") as f:
                    meta = json.load(f)
            store = cls(meta["dim"], meta["metric"], meta["index"], **meta["index_kwargs"])
            store.alive = state.pop("alive")
            store.index.load_state(state)
            store.ids, store.metadata = [_saved_id(i) for i in meta["ids"]], meta["metadata"]
            sizes = {len(store.ids), len(store.metadata), len(store.alive), len(store.index)}
            if len(sizes) != 1:
                raise ValueError(f"ids, metadata and vectors differ in length: {sorted(sizes)}")
        except (FileNotFoundError, PermissionError, MemoryError):
            raise
        except Exception as e:  # zipfile, zlib, json and NumPy each have their own errors for damaged data
            raise ValueError(f"{path} is not a vector store or is damaged: {type(e).__name__}: {e}") from e
        store._pos = {i: p for p, i in enumerate(store.ids)}
        store._next = meta.get("next_id", len(store.ids))
        return store


def recall_at_k(found: np.ndarray, truth: np.ndarray, k: int) -> float:
    """Mean fraction of the true ``k`` nearest neighbours (all of them, if there are fewer) that were returned."""
    recall = []
    for f, t in zip(found, truth):
        best = set(np.asarray(t)[:k].tolist()) - {-1}
        recall.append(len(best & set(np.asarray(f)[:k].tolist())) / len(best) if best else 1.0)
    return float(np.mean(recall))
