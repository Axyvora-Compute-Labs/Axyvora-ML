"""k-nearest-neighbour classification and regression (brute force, chunked)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseEstimator, ClassifierMixin, RegressorMixin, check_array, check_target
from .cluster import pairwise_sq_distances

__all__ = ["KNeighborsClassifier", "KNeighborsRegressor"]


class _KNNBase(BaseEstimator):
    def __init__(self, n_neighbors: int = 5, weights: str = "uniform") -> None:
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors, self.weights = n_neighbors, weights

    def fit(self, x: Any, y: Any) -> "_KNNBase":
        self._x = check_array(x)
        self._y = check_target(y)
        return self

    def kneighbors(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
        """``(distances, indices)`` of the ``n_neighbors`` closest training points."""
        if not hasattr(self, "_x"):
            self._check_fitted("_x")
        xa = check_array(x)
        k = min(self.n_neighbors, len(self._x))
        dists, idxs = [], []
        for s in range(0, len(xa), 1024):
            d = pairwise_sq_distances(xa[s:s + 1024], self._x)
            idx = np.argpartition(d, k - 1, axis=1)[:, :k]
            dd = np.take_along_axis(d, idx, 1)
            order = np.argsort(dd, axis=1)
            idxs.append(np.take_along_axis(idx, order, 1))
            dists.append(np.sqrt(np.take_along_axis(dd, order, 1)))
        return np.concatenate(dists), np.concatenate(idxs)

    def _weights(self, dist: np.ndarray) -> np.ndarray:
        if self.weights == "uniform":
            return np.ones_like(dist)
        w = 1.0 / np.maximum(dist, 1e-12)
        exact = dist < 1e-12
        return np.where(exact.any(1, keepdims=True), exact.astype(float), w)


class KNeighborsClassifier(_KNNBase, ClassifierMixin):
    def fit(self, x: Any, y: Any) -> "KNeighborsClassifier":
        super().fit(x, y)
        self.classes_, self._yi = np.unique(self._y, return_inverse=True)
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        dist, idx = self.kneighbors(x)
        w = self._weights(dist)
        votes = np.zeros((len(idx), len(self.classes_)))
        np.add.at(votes, (np.arange(len(idx))[:, None], self._yi[idx]), w)
        return votes / votes.sum(1, keepdims=True)

    def predict(self, x: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(1)]


class KNeighborsRegressor(_KNNBase, RegressorMixin):
    def predict(self, x: Any) -> np.ndarray:
        dist, idx = self.kneighbors(x)
        w = self._weights(dist)
        yv = self._y.astype(np.float64)[idx]
        if yv.ndim == 3:
            return (yv * w[..., None]).sum(1) / w.sum(1, keepdims=True)
        return (yv * w).sum(1) / w.sum(1)
