"""Clustering: k-means (k-means++ init) and DBSCAN."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .base import BaseEstimator, check_array

__all__ = ["KMeans", "DBSCAN", "pairwise_sq_distances"]


def pairwise_sq_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between rows of ``a`` and ``b``."""
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.maximum(d, 0.0)


class KMeans(BaseEstimator):
    """Lloyd's k-means with k-means++ seeding and ``n_init`` restarts."""

    def __init__(self, n_clusters: int = 8, n_init: int = 10, max_iter: int = 300, tol: float = 1e-4,
                 random_state: Optional[int] = None) -> None:
        self.n_clusters, self.n_init, self.max_iter = n_clusters, n_init, max_iter
        self.tol, self.random_state = tol, random_state

    def _init_centers(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(x)
        centers = [x[rng.integers(n)]]
        d2 = pairwise_sq_distances(x, centers[0][None])[:, 0]
        for _ in range(1, self.n_clusters):
            total = d2.sum()
            idx = rng.choice(n, p=d2 / total) if total > 0 else rng.integers(n)
            centers.append(x[idx])
            d2 = np.minimum(d2, pairwise_sq_distances(x, x[idx][None])[:, 0])
        return np.array(centers)

    def _lloyd(self, x: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
        scale = max(float(x.var(0).mean()), 1e-12)
        for it in range(self.max_iter):  # noqa: B007 - `it` reported after the loop
            d = pairwise_sq_distances(x, centers)
            labels = d.argmin(1)
            new = np.array([x[labels == k].mean(0) if np.any(labels == k) else centers[k]
                            for k in range(self.n_clusters)])
            shift = ((new - centers) ** 2).sum()
            centers = new
            if shift <= self.tol * scale:
                break
        d = pairwise_sq_distances(x, centers)
        labels = d.argmin(1)
        return centers, labels, float(d[np.arange(len(x)), labels].sum()), it + 1

    def fit(self, x: Any, y: Any = None) -> "KMeans":
        xa = check_array(x)
        if len(xa) < self.n_clusters:
            raise ValueError("n_samples must be >= n_clusters")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            res = self._lloyd(xa, self._init_centers(xa, rng))
            if best is None or res[2] < best[2]:
                best = res
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, x: Any) -> np.ndarray:
        self._check_fitted("cluster_centers_")
        return pairwise_sq_distances(check_array(x), self.cluster_centers_).argmin(1)

    def fit_predict(self, x: Any, y: Any = None) -> np.ndarray:
        return self.fit(x).labels_

    def transform(self, x: Any) -> np.ndarray:
        """Distances to each cluster center."""
        return np.sqrt(pairwise_sq_distances(check_array(x), self.cluster_centers_))

    def score(self, x: Any, y: Any = None) -> float:
        d = pairwise_sq_distances(check_array(x), self.cluster_centers_)
        return -float(d.min(1).sum())


class DBSCAN(BaseEstimator):
    """Density-based clustering; noise points get label ``-1``."""

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        self.eps, self.min_samples = eps, min_samples

    def fit(self, x: Any, y: Any = None) -> "DBSCAN":
        xa = check_array(x)
        n = len(xa)
        eps2 = self.eps ** 2
        neighbors = []
        for start in range(0, n, 1024):  # chunk to bound memory
            d = pairwise_sq_distances(xa[start:start + 1024], xa)
            neighbors.extend(np.flatnonzero(row <= eps2) for row in d)
        core = np.array([len(nb) >= self.min_samples for nb in neighbors])
        labels = np.full(n, -1, dtype=np.int64)
        cluster = 0
        for i in range(n):
            if labels[i] != -1 or not core[i]:
                continue
            labels[i] = cluster
            stack = [i]
            while stack:
                p = stack.pop()
                if not core[p]:
                    continue
                for q in neighbors[p]:
                    if labels[q] == -1:
                        labels[q] = cluster
                        stack.append(q)
            cluster += 1
        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(core)
        self.n_clusters_ = cluster
        return self

    def fit_predict(self, x: Any, y: Any = None) -> np.ndarray:
        return self.fit(x).labels_
