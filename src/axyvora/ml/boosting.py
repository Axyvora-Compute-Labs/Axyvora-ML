"""Histogram gradient boosting: features are binned to one byte, so a split costs the bins, not the rows.

The algorithm of LightGBM and of scikit-learn's estimators of the same names: trees grow leaf by leaf, the split
with the largest gain first, and the histogram of a larger child is its parent's minus its sibling's. Missing
values (NaN) are allowed: each split learns the side they go to.
"""

from __future__ import annotations

import heapq
from typing import Any, NamedTuple, Optional

import numpy as np

from .base import BaseEstimator, ClassifierMixin, RegressorMixin, check_target
from .preprocessing import train_test_split

__all__ = ["HistGradientBoostingClassifier", "HistGradientBoostingRegressor"]

_MISSING = 255  # the bin of NaN
_BINS = 256


def _check(x: Any) -> np.ndarray:
    a = np.asarray(x.numpy() if hasattr(x, "numpy") else x, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {a.shape}")
    if np.isinf(a).any():
        raise ValueError("input contains infinity (NaN is allowed: it means missing)")
    return a


def _thresholds(col: np.ndarray, max_bins: int, rng: np.random.Generator) -> np.ndarray:
    col = col[~np.isnan(col)]
    if len(col) > 200_000:
        col = rng.choice(col, 200_000, replace=False)
    values = np.unique(col)
    if len(values) <= max_bins:
        return values[:-1] + np.diff(values) / 2
    return np.unique(np.percentile(col, np.linspace(0, 100, max_bins + 1)[1:-1], method="midpoint"))


def _quantile(values: np.ndarray, q: float, weight: Optional[np.ndarray]) -> float:
    if weight is None:
        return float(np.quantile(values, q))
    order = np.argsort(values)
    cum = np.cumsum(weight[order])
    return float(values[order][min(np.searchsorted(cum, q * cum[-1]), len(values) - 1)])


class _Split(NamedTuple):
    gain: float
    feature: int
    bin: int
    missing_left: bool


class _HistTree:
    """One tree over binned features ``codes`` ``(features, rows)``."""

    def __init__(self, est: "_HistBoosting") -> None:
        self.est = est
        self.feature: list = []
        self.bin: list = []
        self.missing_left: list = []
        self.left: list = []
        self.right: list = []
        self.value: list = []
        self.gains: list = []

    def _node(self) -> int:
        for column, start in ((self.feature, -1), (self.bin, 0), (self.missing_left, False), (self.left, -1),
                              (self.right, -1), (self.value, 0.0), (self.gains, 0.0)):
            column.append(start)
        return len(self.feature) - 1

    @staticmethod
    def _histogram(codes: np.ndarray, rows: np.ndarray, g: np.ndarray, h: Optional[np.ndarray]) -> np.ndarray:
        """``(3, features, bins)``: sums of the gradient and the hessian, and counts."""
        d, m = len(codes), len(rows)
        out = np.empty((3, d, _BINS))
        step = max(1, (1 << 20) // max(m, 1))
        g, h = g[rows], None if h is None else h[rows]
        for a in range(0, d, step):
            part = codes[a:a + step, rows].astype(np.intp)
            k = len(part)
            part += np.arange(k)[:, None] * _BINS
            flat = part.ravel()

            def total(w: Optional[np.ndarray], flat: np.ndarray = flat, k: int = k) -> np.ndarray:
                w = None if w is None else np.broadcast_to(w, (k, m)).ravel()
                return np.bincount(flat, w, minlength=k * _BINS).reshape(k, _BINS)

            out[0, a:a + k], out[2, a:a + k] = total(g), total(None)
            out[1, a:a + k] = out[2, a:a + k] if h is None else total(h)
        return out

    def _best(self, hist: np.ndarray) -> Optional[_Split]:
        est = self.est
        total = hist[:, 0].sum(axis=1)  # the same for every feature
        missing = hist[:, :, _MISSING]
        right_missing = np.cumsum(hist[:, :, :_MISSING], axis=2)  # what goes left, with NaN on the right
        left = np.stack([right_missing, right_missing + missing[:, :, None]], axis=1)  # (3, 2, features, bins)
        right = total[:, None, None, None] - left
        lam = est.l2_regularization
        ok = ((left[2] >= est.min_samples_leaf) & (right[2] >= est.min_samples_leaf)
              & (left[1] >= 1e-3) & (right[1] >= 1e-3))
        if not ok.any():
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = left[0] ** 2 / (left[1] + lam) + right[0] ** 2 / (right[1] + lam)
        gain = np.where(ok, gain, -np.inf)
        side, f, b = np.unravel_index(int(np.argmax(gain)), gain.shape)
        parent = total[0] ** 2 / (total[1] + lam)
        best = float(gain[side, f, b] - parent)
        if not best > 1e-12 * max(1.0, parent):
            return None
        if missing[2, f] == 0:  # NaN was never seen here: send it with the majority
            side = left[2, 0, f, b] >= right[2, 0, f, b]
        return _Split(best, int(f), int(b), bool(side))

    def fit(self, codes: np.ndarray, g: np.ndarray, h: Optional[np.ndarray]) -> list:
        """Grow the tree; returns ``[(leaf, rows)]``."""
        est, leaves, heap = self.est, {}, []
        rows = np.arange(codes.shape[1])

        def add(rows: np.ndarray, hist: Optional[np.ndarray], depth: int) -> None:
            node = self._node()
            leaves[node] = rows
            deep = est.max_depth is not None and depth >= est.max_depth
            split = None if deep or hist is None else self._best(hist)
            if split is not None:
                heapq.heappush(heap, (-split.gain, node, split, hist, depth))

        add(rows, self._histogram(codes, rows, g, h), 0)
        while heap and len(leaves) < est.max_leaf_nodes:
            _, node, split, hist, depth = heapq.heappop(heap)
            rows = leaves.pop(node)
            code = codes[split.feature, rows]
            goes_left = code <= split.bin
            if split.missing_left:
                goes_left |= code == _MISSING
            a, b = rows[goes_left], rows[~goes_left]
            if len(a) <= len(b):
                ha = self._histogram(codes, a, g, h)
                hb = hist - ha
            else:
                hb = self._histogram(codes, b, g, h)
                ha = hist - hb
            self.feature[node], self.bin[node], self.missing_left[node] = split.feature, split.bin, split.missing_left
            self.gains[node] = split.gain
            self.left[node] = len(self.feature)
            add(a, ha, depth + 1)
            self.right[node] = len(self.feature)
            add(b, hb, depth + 1)
        for node, rows in leaves.items():
            hess = float(len(rows)) if h is None else float(h[rows].sum())
            self.value[node] = -float(g[rows].sum()) / max(hess + est.l2_regularization, 1e-12)
        return list(leaves.items())

    def freeze(self) -> "_HistTree":
        self.feature, self.bin = np.array(self.feature), np.array(self.bin)
        self.missing_left, self.value = np.array(self.missing_left), np.array(self.value)
        self.left, self.right, self.gains = np.array(self.left), np.array(self.right), np.array(self.gains)
        del self.est
        return self

    def predict(self, codes: np.ndarray) -> np.ndarray:
        node = np.zeros(codes.shape[1], dtype=np.intp)
        rows = np.arange(codes.shape[1]) if self.feature[0] >= 0 else np.empty(0, dtype=np.intp)
        while len(rows):
            at = node[rows]
            code = codes[self.feature[at], rows]
            left = (code <= self.bin[at]) | ((code == _MISSING) & self.missing_left[at])
            at = np.where(left, self.left[at], self.right[at])
            node[rows] = at
            rows = rows[self.feature[at] >= 0]
        return self.value[node]


class _HistBoosting(BaseEstimator):
    def _validate(self) -> None:
        if not 2 <= self.max_bins <= 255:
            raise ValueError(f"max_bins must be from 2 to 255, got {self.max_bins}")
        if self.max_iter < 1 or self.max_leaf_nodes < 2 or self.min_samples_leaf < 1 or self.l2_regularization < 0:
            raise ValueError("need max_iter >= 1, max_leaf_nodes >= 2, min_samples_leaf >= 1, l2_regularization >= 0")

    def _bin(self, x: np.ndarray) -> np.ndarray:
        codes = np.empty((x.shape[1], x.shape[0]), dtype=np.uint8)
        for j, t in enumerate(self.bin_thresholds_):
            codes[j] = np.searchsorted(t, x[:, j], side="left")
            codes[j][np.isnan(x[:, j])] = _MISSING
        return codes

    def _fit(self, x: Any, y: np.ndarray, weight: Any, stratify: Any) -> None:
        self._validate()
        x = _check(x)
        if len(x) != len(y) or not len(x):
            raise ValueError(f"x has {len(x)} rows and y has {len(y)}")
        w = None if weight is None else np.asarray(weight, dtype=np.float64)
        if w is not None and (w.shape != (len(x),) or not np.isfinite(w).all() or (w < 0).any() or not w.sum() > 0):
            raise ValueError("sample_weight needs one finite number >= 0 per row, and not only zeros")
        rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = x.shape[1]
        rows, held = np.arange(len(x)), None
        if self.early_stopping:
            rows, held = train_test_split(rows, test_size=float(self.validation_fraction), stratify=stratify,
                                          random_state=int(rng.integers(2 ** 31)))
            if not len(rows) or not len(held):
                raise ValueError("too few rows for early stopping")
        self.bin_thresholds_ = [_thresholds(x[rows, j], self.max_bins, rng) for j in range(x.shape[1])]
        codes = self._bin(x[rows])
        yt, wt = y[rows], None if w is None else w[rows]
        self.init_ = self._baseline(yt, wt)
        raw = np.tile(self.init_, (len(rows), 1))
        if held is not None:
            codes_v, yv, wv = self._bin(x[held]), y[held], None if w is None else w[held]
            raw_v = np.tile(self.init_, (len(held), 1))
            best, best_at = self._loss(yv, raw_v, wv), 0
        self.estimators_: list = []
        self.validation_score_: list = []
        for _ in range(self.max_iter):
            g, h = self._gradients(yt, raw)
            if wt is not None:
                g, h = g * wt[:, None], np.broadcast_to(wt[:, None], g.shape) if h is None else h * wt[:, None]
            stage = []
            for k in range(raw.shape[1]):
                tree = _HistTree(self)
                leaves = tree.fit(codes, g[:, k], None if h is None else h[:, k])
                for leaf, r in leaves:
                    value = self._leaf(yt[r] - raw[r, k], None if wt is None else wt[r])
                    tree.value[leaf] = self.learning_rate * (tree.value[leaf] if value is None else value)
                for leaf, r in leaves:
                    raw[r, k] += tree.value[leaf]
                stage.append(tree.freeze())
            self.estimators_.append(stage)
            if held is not None:
                for k, tree in enumerate(stage):
                    raw_v[:, k] += tree.predict(codes_v)
                loss = self._loss(yv, raw_v, wv)
                self.validation_score_.append(loss)
                if loss < best - self.tol:
                    best, best_at = loss, len(self.estimators_)
                elif len(self.estimators_) - best_at >= self.n_iter_no_change:
                    break
        if held is not None:
            self.estimators_ = self.estimators_[:max(best_at, 1)]
        self.n_iter_ = len(self.estimators_)
        gains = np.zeros(x.shape[1])
        for stage in self.estimators_:
            for tree in stage:
                split = tree.feature >= 0
                np.add.at(gains, tree.feature[split], tree.gains[split])
        self.feature_importances_ = gains / gains.sum() if gains.sum() > 0 else gains

    def _leaf(self, residual: np.ndarray, weight: Optional[np.ndarray]) -> Optional[float]:
        return None

    def _raw(self, x: Any) -> np.ndarray:
        self._check_fitted("estimators_")
        x = _check(x)
        if x.shape[1] != self.n_features_in_:
            raise ValueError(f"the model was fitted on {self.n_features_in_} features, got {x.shape[1]}")
        codes = self._bin(x)
        raw = np.tile(self.init_, (len(x), 1))
        for stage in self.estimators_:
            for k, tree in enumerate(stage):
                raw[:, k] += tree.predict(codes)
        return raw


class HistGradientBoostingRegressor(_HistBoosting, RegressorMixin):
    """Fast gradient boosting for regression; NaN means missing.

    ``loss`` is ``"squared_error"``, ``"absolute_error"`` (the median, robust to outliers) or ``"quantile"``
    (the ``quantile`` of the target: two of them make an interval, see :class:`.ConformalRegressor`). With
    ``early_stopping`` a ``validation_fraction`` of the rows decides the number of trees: training stops after
    ``n_iter_no_change`` rounds without progress and keeps the best. ``feature_importances_`` are shares of the
    total gain.
    """

    def __init__(self, loss: str = "squared_error", quantile: float = 0.5, learning_rate: float = 0.1,
                 max_iter: int = 100, max_leaf_nodes: int = 31, max_depth: Optional[int] = None,
                 min_samples_leaf: int = 20, l2_regularization: float = 0.0, max_bins: int = 255,
                 early_stopping: bool = False, validation_fraction: float = 0.1, n_iter_no_change: int = 10,
                 tol: float = 1e-7, random_state: Optional[int] = None) -> None:
        self.loss, self.quantile, self.learning_rate, self.max_iter = loss, quantile, learning_rate, max_iter
        self.max_leaf_nodes, self.max_depth, self.min_samples_leaf = max_leaf_nodes, max_depth, min_samples_leaf
        self.l2_regularization, self.max_bins, self.early_stopping = l2_regularization, max_bins, early_stopping
        self.validation_fraction, self.n_iter_no_change, self.tol = validation_fraction, n_iter_no_change, tol
        self.random_state = random_state

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> "HistGradientBoostingRegressor":
        if self.loss not in ("squared_error", "absolute_error", "quantile"):
            raise ValueError(f"loss must be 'squared_error', 'absolute_error' or 'quantile', got {self.loss!r}")
        if self.loss == "quantile" and not 0 < self.quantile < 1:
            raise ValueError(f"quantile must be between 0 and 1, got {self.quantile}")
        ya = check_target(y).astype(np.float64)
        if ya.ndim != 1 or not np.isfinite(ya).all():
            raise ValueError("y must hold one finite number per row")
        self._fit(x, ya, sample_weight, None)
        return self

    @property
    def _q(self) -> float:
        return self.quantile if self.loss == "quantile" else 0.5

    def _baseline(self, y: np.ndarray, w: Optional[np.ndarray]) -> np.ndarray:
        return np.array([np.average(y, weights=w) if self.loss == "squared_error" else _quantile(y, self._q, w)])

    def _gradients(self, y: np.ndarray, raw: np.ndarray) -> tuple:
        if self.loss == "squared_error":
            return raw - y[:, None], None
        return np.where(y[:, None] >= raw, -self._q, 1 - self._q), None

    def _leaf(self, residual: np.ndarray, weight: Optional[np.ndarray]) -> Optional[float]:
        return None if self.loss == "squared_error" else _quantile(residual, self._q, weight)

    def _loss(self, y: np.ndarray, raw: np.ndarray, w: Optional[np.ndarray]) -> float:
        r = y - raw[:, 0]
        each = r ** 2 / 2 if self.loss == "squared_error" else np.maximum(self._q * r, (self._q - 1) * r)
        return float(np.average(each, weights=w))

    def predict(self, x: Any) -> np.ndarray:
        return self._raw(x)[:, 0]


class HistGradientBoostingClassifier(_HistBoosting, ClassifierMixin):
    """Fast gradient boosting for two or more classes with the log loss; NaN means missing.

    The options are those of :class:`HistGradientBoostingRegressor`; the validation rows of ``early_stopping`` keep
    the class proportions.
    """

    def __init__(self, learning_rate: float = 0.1, max_iter: int = 100, max_leaf_nodes: int = 31,
                 max_depth: Optional[int] = None, min_samples_leaf: int = 20, l2_regularization: float = 0.0,
                 max_bins: int = 255, early_stopping: bool = False, validation_fraction: float = 0.1,
                 n_iter_no_change: int = 10, tol: float = 1e-7, random_state: Optional[int] = None) -> None:
        self.learning_rate, self.max_iter, self.max_leaf_nodes = learning_rate, max_iter, max_leaf_nodes
        self.max_depth, self.min_samples_leaf, self.l2_regularization = max_depth, min_samples_leaf, l2_regularization
        self.max_bins, self.early_stopping, self.validation_fraction = max_bins, early_stopping, validation_fraction
        self.n_iter_no_change, self.tol, self.random_state = n_iter_no_change, tol, random_state

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> "HistGradientBoostingClassifier":
        self.classes_, index = np.unique(check_target(y), return_inverse=True)
        index = index.reshape(-1)
        if len(self.classes_) < 2:
            raise ValueError("need at least two classes")
        self._fit(x, index, sample_weight, index)
        return self

    def _baseline(self, y: np.ndarray, w: Optional[np.ndarray]) -> np.ndarray:
        p = np.bincount(y, w, minlength=len(self.classes_)).astype(np.float64)
        p = np.clip(p / p.sum(), 1e-12, 1 - 1e-12)
        return np.array([np.log(p[1] / p[0])]) if len(p) == 2 else np.log(p)

    @staticmethod
    def _log_proba(raw: np.ndarray) -> np.ndarray:
        if raw.shape[1] == 1:
            return -np.concatenate([np.logaddexp(0, raw), np.logaddexp(0, -raw)], axis=1)
        z = raw - raw.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    def _gradients(self, y: np.ndarray, raw: np.ndarray) -> tuple:
        p = np.exp(self._log_proba(raw))
        if raw.shape[1] == 1:
            p = p[:, 1:]
            return p - y[:, None], p * (1 - p)
        g = p.copy()
        g[np.arange(len(y)), y] -= 1
        return g, p * (1 - p)

    def _loss(self, y: np.ndarray, raw: np.ndarray, w: Optional[np.ndarray]) -> float:
        return float(np.average(-self._log_proba(raw)[np.arange(len(y)), y], weights=w))

    def decision_function(self, x: Any) -> np.ndarray:
        """Log-odds: ``(rows,)`` for two classes, ``(rows, classes)`` for more."""
        raw = self._raw(x)
        return raw[:, 0] if raw.shape[1] == 1 else raw

    def predict_proba(self, x: Any) -> np.ndarray:
        return np.exp(self._log_proba(self._raw(x)))

    def predict(self, x: Any) -> np.ndarray:
        return self.classes_[self._log_proba(self._raw(x)).argmax(axis=1)]
