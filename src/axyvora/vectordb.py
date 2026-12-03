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
callable ``f(metadata) -> bool``; approximate indexes over-fetch and post-filter, the flat index
filters exactly. Saved stores are ``.npz`` + JSON (no pickle).
"""

from __future__ import annotations

import heapq
import json
import os
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

__all__ = ["FlatIndex", "IVFIndex", "HNSWIndex", "VectorStore", "recall_at_k", "kmeans"]


def _prep(x: Any, metric: str) -> np.ndarray:
    v = np.atleast_2d(np.asarray(x, dtype=np.float32))
    if metric == "cosine":
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return v


def _scores(q: np.ndarray, x: np.ndarray, metric: str, x_sq: Optional[np.ndarray] = None) -> np.ndarray:
    s = q @ x.T
    if metric == "l2":
        xs = x_sq if x_sq is not None else (x * x).sum(1)
        s = 2 * s - xs[None, :] - (q * q).sum(1)[:, None]
    return s


def _topk(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, scores.shape[1])
    if k <= 0:
        return np.zeros((scores.shape[0], 0), np.int64), np.zeros((scores.shape[0], 0), scores.dtype)
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, 1)
    order = np.argsort(-part, axis=1, kind="stable")
    return np.take_along_axis(idx, order, 1), np.take_along_axis(part, order, 1)


def kmeans(x: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> np.ndarray:
    """Lloyd's k-means with k-means++ seeding; returns the centroids."""
    rng = np.random.default_rng(seed)
    n = len(x)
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
        assign = _topk(_scores(x, c, "l2"), 1)[0][:, 0]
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


class FlatIndex:
    def __init__(self, dim: int, metric: str = "cosine") -> None:
        if metric not in ("cosine", "ip", "l2"):
            raise ValueError("metric must be 'cosine', 'ip' or 'l2'")
        self.dim, self.metric = int(dim), metric
        self.vectors = np.zeros((0, dim), np.float32)
        self._sq = np.zeros(0, np.float32)

    def __len__(self) -> int:
        return len(self.vectors)

    def add(self, x: Any) -> None:
        v = _prep(x, self.metric)
        if v.shape[1] != self.dim:
            raise ValueError(f"expected vectors of dimension {self.dim}, got {v.shape[1]}")
        self.vectors = np.concatenate([self.vectors, v])
        self._sq = (self.vectors * self.vectors).sum(1)

    def search(self, q: Any, k: int, mask: Optional[np.ndarray] = None, block: int = 65536) -> tuple:
        q = _prep(q, self.metric)
        best_i = np.zeros((len(q), 0), np.int64)
        best_s = np.zeros((len(q), 0), np.float32)
        for s in range(0, len(self.vectors), block):
            sc = _scores(q, self.vectors[s:s + block], self.metric, self._sq[s:s + block])
            if mask is not None:
                sc = np.where(mask[s:s + block][None], sc, -np.inf)
            i, v = _topk(sc, k)
            best_i, best_s = np.concatenate([best_i, i + s], 1), np.concatenate([best_s, v], 1)
            j, best_s = _topk(best_s, k)
            best_i = np.take_along_axis(best_i, j, 1)
        return best_i, best_s

    def state(self) -> dict:
        return {"vectors": self.vectors}

    def load_state(self, s: dict) -> None:
        self.vectors = s["vectors"]
        self._sq = (self.vectors * self.vectors).sum(1)


class IVFIndex(FlatIndex):
    def __init__(self, dim: int, metric: str = "cosine", nlist: int = 100, nprobe: int = 8,
                 train_size: int = 50_000, seed: int = 0) -> None:
        super().__init__(dim, metric)
        self.nlist, self.nprobe, self.train_size, self.seed = int(nlist), int(nprobe), int(train_size), seed
        self.centroids: Optional[np.ndarray] = None
        self.assign = np.zeros(0, np.int64)

    def train(self, x: Any) -> None:
        v = _prep(x, self.metric)
        rng = np.random.default_rng(self.seed)
        sample = v[rng.choice(len(v), size=min(len(v), self.train_size), replace=False)]
        self.centroids = kmeans(sample, self.nlist, seed=self.seed)

    def add(self, x: Any) -> None:
        if self.centroids is None:
            self.train(x)
        v = _prep(x, self.metric)
        super().add(v)
        a = _topk(_scores(v, self.centroids, "l2"), 1)[0][:, 0]
        self.assign = np.concatenate([self.assign, a])
        self._lists = [np.flatnonzero(self.assign == c) for c in range(len(self.centroids))]

    def search(self, q: Any, k: int, mask: Optional[np.ndarray] = None, block: int = 0) -> tuple:
        q = _prep(q, self.metric)
        probe = _topk(_scores(q, self.centroids, "l2"), self.nprobe)[0]
        out_i = np.full((len(q), k), -1, np.int64)
        out_s = np.full((len(q), k), -np.inf, np.float32)
        for r in range(len(q)):
            cand = np.concatenate([self._lists[c] for c in probe[r]]) if len(probe[r]) else np.zeros(0, np.int64)
            if mask is not None:
                cand = cand[mask[cand]]
            if cand.size == 0:
                continue
            sc = _scores(q[r:r + 1], self.vectors[cand], self.metric, self._sq[cand])
            i, s = _topk(sc, k)
            out_i[r, :i.shape[1]], out_s[r, :i.shape[1]] = cand[i[0]], s[0]
        return out_i, out_s

    def state(self) -> dict:
        return {"vectors": self.vectors, "centroids": self.centroids, "assign": self.assign}

    def load_state(self, s: dict) -> None:
        super().load_state(s)
        self.centroids, self.assign = s["centroids"], s["assign"]
        self._lists = [np.flatnonzero(self.assign == c) for c in range(len(self.centroids))]


class HNSWIndex(FlatIndex):
    def __init__(self, dim: int, metric: str = "cosine", M: int = 16, ef_construction: int = 100,  # noqa: N803
                 ef_search: int = 64, seed: int = 0) -> None:
        super().__init__(dim, metric)
        self.M, self.M0, self.ef_construction, self.ef_search = M, 2 * M, ef_construction, ef_search
        self.mult = 1 / np.log(M)
        self.rng = np.random.default_rng(seed)
        self.levels: list[int] = []
        self.graph: list[dict[int, list[int]]] = []  # per level: node -> neighbours
        self.entry = -1

    def _dist(self, q: np.ndarray, ids: Sequence[int]) -> np.ndarray:
        """Distance = negative score (smaller is closer)."""
        return -_scores(q[None], self.vectors[np.asarray(ids)], self.metric, self._sq[np.asarray(ids)])[0]

    def _search_layer(self, q: np.ndarray, entries: list[int], ef: int, level: int,
                      allowed: Optional[np.ndarray] = None) -> list[tuple[float, int]]:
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
        v = _prep(x, self.metric)
        start = len(self.vectors)
        FlatIndex.add(self, v)
        for i in range(start, len(self.vectors)):
            self._insert(i)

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
        q = _prep(q, self.metric)
        out_i = np.full((len(q), k), -1, np.int64)
        out_s = np.full((len(q), k), -np.inf, np.float32)
        if self.entry < 0:
            return out_i, out_s
        ef = max(self.ef_search, k)
        for r in range(len(q)):
            ep = [self.entry]
            for lv in range(self.levels[self.entry], 0, -1):
                ep = [self._search_layer(q[r], ep, 1, lv)[0][1]]
            res = self._search_layer(q[r], ep, ef if mask is None else ef * 4, 0)
            if mask is not None:
                res = [(d, n) for d, n in res if mask[n]]
            res = res[:k]
            out_i[r, :len(res)] = [n for _, n in res]
            out_s[r, :len(res)] = [-d for d, _ in res]
        return out_i, out_s

    def state(self) -> dict:
        edges = [(lv, n, m) for lv, g in enumerate(self.graph) for n, ms in g.items() for m in ms]
        nodes = [(lv, n) for lv, g in enumerate(self.graph) for n in g]
        return {"vectors": self.vectors, "levels": np.asarray(self.levels, np.int64),
                "edges": np.asarray(edges, np.int64).reshape(-1, 3),
                "nodes": np.asarray(nodes, np.int64).reshape(-1, 2), "entry": np.asarray(self.entry)}

    def load_state(self, s: dict) -> None:
        FlatIndex.load_state(self, s)
        self.levels = s["levels"].tolist()
        self.entry = int(s["entry"])
        self.graph = [{} for _ in range((max(self.levels) + 1) if self.levels else 0)]
        for lv, n in s["nodes"]:
            self.graph[lv][int(n)] = []
        for lv, n, m in s["edges"]:
            self.graph[lv][int(n)].append(int(m))


_INDEXES = {"flat": FlatIndex, "ivf": IVFIndex, "hnsw": HNSWIndex}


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

    def __len__(self) -> int:
        return int(self.alive.sum())

    def add(self, vectors: Any, ids: Optional[Sequence[Any]] = None, metadata: Optional[Sequence[dict]] = None) -> list:
        v = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        n = len(v)
        ids = list(ids) if ids is not None else list(range(len(self.ids), len(self.ids) + n))
        if len(ids) != n:
            raise ValueError("ids and vectors differ in length")
        dup = [i for i in ids if i in self._pos and self.alive[self._pos[i]]]
        if dup:
            raise ValueError(f"ids already present: {dup[:5]} (delete them first)")
        meta = list(metadata) if metadata is not None else [{} for _ in range(n)]
        self.index.add(v)
        for i, m in zip(ids, meta):
            self._pos[i] = len(self.ids)
            self.ids.append(i)
            self.metadata.append(dict(m))
        self.alive = np.concatenate([self.alive, np.ones(n, dtype=bool)])
        return ids

    def delete(self, ids: Sequence[Any]) -> int:
        n = 0
        for i in ids:
            p = self._pos.get(i)
            if p is not None and self.alive[p]:
                self.alive[p] = False
                n += 1
        return n

    def _mask(self, where: Union[dict, Callable, None]) -> np.ndarray:
        if where is None:
            return self.alive
        if callable(where):
            ok = np.fromiter((bool(where(m)) for m in self.metadata), dtype=bool, count=len(self.metadata))
        else:
            def match(m: dict) -> bool:
                for k, v in where.items():
                    if isinstance(v, (list, tuple, set)):
                        if m.get(k) not in v:
                            return False
                    elif m.get(k) != v:
                        return False
                return True

            ok = np.fromiter((match(m) for m in self.metadata), dtype=bool, count=len(self.metadata))
        return ok & self.alive

    def search(self, query: Any, k: int = 5, where: Union[dict, Callable, None] = None) -> Any:
        """Top-``k`` ``(id, score, metadata)`` per query (a list for one query, a list of lists for many)."""
        q = np.atleast_2d(np.asarray(query, dtype=np.float32))
        mask = self._mask(where)
        idx, sc = self.index.search(q, k, mask=None if mask.all() else mask)
        out = [[(self.ids[i], float(s), self.metadata[i]) for i, s in zip(ri, rs) if i >= 0 and np.isfinite(s)]
               for ri, rs in zip(idx, sc)]
        return out[0] if np.asarray(query).ndim == 1 else out

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        np.savez(os.path.join(path, "index.npz"), alive=self.alive, **self.index.state())
        with open(os.path.join(path, "store.json"), "w", encoding="utf-8") as f:
            json.dump({"dim": self.dim, "metric": self.metric, "index": self.index_type,
                       "index_kwargs": self.index_kwargs, "ids": self.ids, "metadata": self.metadata}, f)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        with open(os.path.join(path, "store.json"), encoding="utf-8") as f:
            meta = json.load(f)
        store = cls(meta["dim"], meta["metric"], meta["index"], **meta["index_kwargs"])
        with np.load(os.path.join(path, "index.npz"), allow_pickle=False) as z:
            state = {k: z[k] for k in z.files}
        store.alive = state.pop("alive")
        store.index.load_state(state)
        store.ids, store.metadata = meta["ids"], meta["metadata"]
        store._pos = {i: p for p, i in enumerate(store.ids)}
        return store


def recall_at_k(found: np.ndarray, truth: np.ndarray, k: int) -> float:
    """Mean fraction of the true ``k`` nearest neighbours that were returned."""
    return float(np.mean([len(set(f[:k]) & set(t[:k])) / k for f, t in zip(found, truth)]))
