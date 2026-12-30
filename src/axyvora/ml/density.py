"""Density models: Gaussian mixtures, and isolation forests for finding anomalies."""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import numpy as np

from .base import BaseEstimator, check_array
from .cluster import KMeans

__all__ = ["GaussianMixture", "IsolationForest"]


def _logsumexp(a: np.ndarray) -> np.ndarray:
    top = a.max(axis=1, keepdims=True)
    return (top + np.log(np.exp(a - top).sum(axis=1, keepdims=True)))[:, 0]


class GaussianMixture(BaseEstimator):
    """A mixture of ``n_components`` Gaussians fitted by expectation maximisation, started from k-means.

    ``covariance_type`` is ``"full"`` or ``"diag"``. ``bic`` and ``aic`` help to choose the number of components (lower
    is better), ``score_samples`` gives the log density of each row, ``sample`` draws new rows.
    """

    def __init__(self, n_components: int = 1, covariance_type: str = "full", tol: float = 1e-3, max_iter: int = 100,
                 reg_covar: float = 1e-6, n_init: int = 1, random_state: Optional[int] = None) -> None:
        self.n_components, self.covariance_type, self.tol, self.max_iter = n_components, covariance_type, tol, max_iter
        self.reg_covar, self.n_init, self.random_state = reg_covar, n_init, random_state

    def fit(self, x: Any, y: Any = None) -> "GaussianMixture":
        x = check_array(x)
        if self.covariance_type not in ("full", "diag"):
            raise ValueError(f"covariance_type must be 'full' or 'diag', got {self.covariance_type!r}")
        if not 1 <= self.n_components <= len(x):
            raise ValueError(f"n_components must be from 1 to the number of rows ({len(x)}), got {self.n_components}")
        rng = np.random.default_rng(self.random_state)
        best: Any = None
        for _ in range(max(1, self.n_init)):
            labels = KMeans(self.n_components, n_init=1, random_state=int(rng.integers(2 ** 31))).fit(x).labels_
            resp = (labels[:, None] == np.arange(self.n_components)).astype(np.float64)
            last, converged = -np.inf, False
            for step in range(1, self.max_iter + 1):  # noqa: B007 - used after the loop
                self._maximise(x, resp)
                joint = self._joint(x)
                each = _logsumexp(joint)
                resp = np.exp(joint - each[:, None])
                bound = float(each.mean())
                if abs(bound - last) < self.tol:
                    converged = True
                    break
                last = bound
            if best is None or bound > best[0]:
                best = (bound, self.weights_, self.means_, self.covariances_, self._chol, converged, step)
        (self.lower_bound_, self.weights_, self.means_, self.covariances_, self._chol, self.converged_,
         self.n_iter_) = best
        return self

    def _maximise(self, x: np.ndarray, resp: np.ndarray) -> None:
        n = resp.sum(axis=0) + 10 * np.finfo(np.float64).eps
        self.weights_ = n / n.sum()
        self.means_ = resp.T @ x / n[:, None]
        if self.covariance_type == "diag":
            var = np.stack([resp[:, k] @ (x - m) ** 2 / n[k] for k, m in enumerate(self.means_)])
            self.covariances_ = var + self.reg_covar
            self._chol = np.sqrt(self.covariances_)
            return
        cov = []
        for k, m in enumerate(self.means_):
            d = x - m
            cov.append((resp[:, k, None] * d).T @ d / n[k] + self.reg_covar * np.eye(x.shape[1]))
        self.covariances_ = np.stack(cov)
        try:
            self._chol = np.linalg.cholesky(self.covariances_)
        except np.linalg.LinAlgError:
            raise ValueError("a component collapsed: use fewer components, scale the features, or raise "
                             "reg_covar") from None

    def _joint(self, x: np.ndarray) -> np.ndarray:
        out = np.empty((len(x), self.n_components))
        for k, (m, c) in enumerate(zip(self.means_, self._chol)):
            full = self.covariance_type == "full"
            z = np.linalg.solve(c, (x - m).T).T if full else (x - m) / c
            out[:, k] = -0.5 * (z * z).sum(axis=1) - np.log(np.diag(c) if full else c).sum()
        return out - 0.5 * x.shape[1] * math.log(2 * math.pi) + np.log(self.weights_)

    def _rows(self, x: Any) -> np.ndarray:
        self._check_fitted("lower_bound_")
        x = check_array(x)
        if x.shape[1] != self.means_.shape[1]:
            raise ValueError(f"the model was fitted on {self.means_.shape[1]} features, got {x.shape[1]}")
        return x

    def score_samples(self, x: Any) -> np.ndarray:
        """The log density at each row."""
        return _logsumexp(self._joint(self._rows(x)))

    def score(self, x: Any, y: Any = None) -> float:
        return float(self.score_samples(x).mean())

    def predict_proba(self, x: Any) -> np.ndarray:
        joint = self._joint(self._rows(x))
        return np.exp(joint - _logsumexp(joint)[:, None])

    def predict(self, x: Any) -> np.ndarray:
        return self._joint(self._rows(x)).argmax(axis=1)

    def _penalty(self) -> int:
        k, d = self.means_.shape
        return k - 1 + k * d + k * (d * (d + 1) // 2 if self.covariance_type == "full" else d)

    def bic(self, x: Any) -> float:
        x = self._rows(x)
        return -2 * self.score(x) * len(x) + self._penalty() * math.log(len(x))

    def aic(self, x: Any) -> float:
        x = self._rows(x)
        return -2 * self.score(x) * len(x) + 2 * self._penalty()

    def sample(self, n_samples: int = 1, random_state: Optional[int] = None) -> tuple:
        """``(rows, component of each row)``."""
        self._check_fitted("lower_bound_")
        rng = np.random.default_rng(random_state)
        labels = rng.choice(self.n_components, size=n_samples, p=self.weights_)
        z = rng.normal(size=(n_samples, self.means_.shape[1]))
        c = self._chol[labels]
        move = np.einsum("nij,nj->ni", c, z) if self.covariance_type == "full" else c * z
        return self.means_[labels] + move, labels


def _average_path(n: np.ndarray) -> np.ndarray:
    """The average depth of an unsuccessful search in a binary search tree of ``n`` rows."""
    n = np.asarray(n, dtype=np.float64)
    big = np.maximum(n, 3)
    return np.where(n > 2, 2 * (np.log(big - 1) + np.euler_gamma) - 2 * (big - 1) / big, np.where(n == 2, 1.0, 0.0))


class IsolationForest(BaseEstimator):
    """Anomaly detection without labels: random splits separate unusual rows after fewer steps (Liu et al. 2008).

    ``predict`` returns 1 for normal rows and -1 for anomalies. The limit is a score of -0.5, or with
    ``contamination=0.01`` the value that marks 1% of the training rows. ``score_samples`` is lower for more
    unusual rows, from -1 to 0.
    """

    def __init__(self, n_estimators: int = 100, max_samples: int = 256, contamination: Union[str, float] = "auto",
                 random_state: Optional[int] = None) -> None:
        self.n_estimators, self.max_samples = n_estimators, max_samples
        self.contamination, self.random_state = contamination, random_state

    def fit(self, x: Any, y: Any = None) -> "IsolationForest":
        x = check_array(x)
        auto = self.contamination == "auto"
        if not auto and not 0 < self.contamination <= 0.5:
            raise ValueError(f"contamination must be 'auto' or in (0, 0.5], got {self.contamination}")
        if self.n_estimators < 1 or self.max_samples < 2 or len(x) < 2:
            raise ValueError("need n_estimators >= 1, max_samples >= 2 and at least two rows")
        rng = np.random.default_rng(self.random_state)
        self._size, self._d = min(self.max_samples, len(x)), x.shape[1]
        limit = math.ceil(math.log2(self._size))
        self.estimators_ = [self._grow(x[rng.choice(len(x), self._size, replace=False)], limit, rng)
                            for _ in range(self.n_estimators)]
        self.offset_ = -0.5 if auto else float(np.quantile(self.score_samples(x), self.contamination))
        return self

    @staticmethod
    def _grow(x: np.ndarray, limit: int, rng: np.random.Generator) -> tuple:
        feature, threshold, right, length = [], [], [], []

        def add(rows: np.ndarray, depth: int) -> None:
            node = len(feature)
            low, high = rows.min(axis=0), rows.max(axis=0)
            usable = np.flatnonzero(high > low)
            leaf = depth >= limit or not len(usable)
            f = 0 if leaf else int(rng.choice(usable))
            t = 0.0 if leaf else float(rng.uniform(low[f], high[f]))
            feature.append(-1 if leaf else f)
            threshold.append(t)
            right.append(-1)
            length.append(depth + float(_average_path(len(rows))))
            if not leaf:
                left = rows[:, f] <= t
                add(rows[left], depth + 1)
                right[node] = len(feature)
                add(rows[~left], depth + 1)

        add(x, 0)
        return np.array(feature), np.array(threshold), np.array(right), np.array(length)

    def score_samples(self, x: Any) -> np.ndarray:
        self._check_fitted("estimators_")
        x = check_array(x)
        if x.shape[1] != self._d:
            raise ValueError(f"the model was fitted on {self._d} features, got {x.shape[1]}")
        total = np.zeros(len(x))
        for feature, threshold, right, length in self.estimators_:
            node = np.zeros(len(x), dtype=np.intp)
            rows = np.arange(len(x)) if feature[0] >= 0 else np.empty(0, dtype=np.intp)
            while len(rows):
                at = node[rows]
                at = np.where(x[rows, feature[at]] <= threshold[at], at + 1, right[at])
                node[rows] = at
                rows = rows[feature[at] >= 0]
            total += length[node]
        return -(2.0 ** (-total / (len(self.estimators_) * float(_average_path(self._size)))))

    def decision_function(self, x: Any) -> np.ndarray:
        """Below 0 for anomalies."""
        return self.score_samples(x) - self.offset_

    def predict(self, x: Any) -> np.ndarray:
        return np.where(self.decision_function(x) < 0, -1, 1)

    def fit_predict(self, x: Any, y: Any = None) -> np.ndarray:
        return self.fit(x).predict(x)
