"""Decision trees (CART), random forests and gradient boosting."""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import numpy as np

from .base import BaseEstimator, ClassifierMixin, RegressorMixin, check_array, check_target

__all__ = ["DecisionTreeClassifier", "DecisionTreeRegressor", "RandomForestClassifier", "RandomForestRegressor",
           "GradientBoostingRegressor", "GradientBoostingClassifier"]

MaxFeatures = Optional[Union[int, float, str]]


def _n_features(max_features: MaxFeatures, d: int) -> int:
    if max_features is None:
        return d
    if max_features == "sqrt":
        return max(1, int(math.sqrt(d)))
    if max_features == "log2":
        return max(1, int(math.log2(d)))
    if isinstance(max_features, float):
        return max(1, int(max_features * d))
    return max(1, min(d, int(max_features)))


class _Tree:
    """Array-based binary tree. ``value`` holds class probabilities or regression means."""

    def __init__(self, criterion: str, max_depth: Optional[int], min_samples_split: int, min_samples_leaf: int,
                 max_features: MaxFeatures, rng: np.random.Generator, n_classes: Optional[int]) -> None:
        self.criterion, self.max_depth = criterion, max_depth if max_depth is not None else 2 ** 31
        self.min_samples_split, self.min_samples_leaf = max(2, min_samples_split), max(1, min_samples_leaf)
        self.max_features, self.rng, self.n_classes = max_features, rng, n_classes

    # -- impurity ---------------------------------------------------------- #
    def _impurity_counts(self, counts: np.ndarray, n: np.ndarray) -> np.ndarray:
        p = counts / n[..., None]
        if self.criterion == "entropy":
            with np.errstate(divide="ignore", invalid="ignore"):
                return -np.where(p > 0, p * np.log2(p), 0.0).sum(-1)
        return 1.0 - (p * p).sum(-1)

    def _node_value(self, y: np.ndarray) -> tuple[np.ndarray, float]:
        if self.n_classes is not None:
            counts = np.bincount(y, minlength=self.n_classes).astype(np.float64)
            imp = float(self._impurity_counts(counts[None], np.array([len(y)], dtype=float))[0])
            return counts / len(y), imp
        mean = float(y.mean())
        return np.array([mean]), float(((y - mean) ** 2).mean())

    def _best_split(self, x: np.ndarray, y: np.ndarray, onehot: Optional[np.ndarray]):
        n, d = x.shape
        feats = np.arange(d)
        k = _n_features(self.max_features, d)
        if k < d:
            feats = self.rng.choice(d, size=k, replace=False)
        nl = np.arange(1, n, dtype=np.float64)
        nr = n - nl
        leaf_ok = (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
        best = (np.inf, -1, 0.0)
        for f in feats:
            col = x[:, f]
            order = np.argsort(col, kind="mergesort")
            xs = col[order]
            valid = leaf_ok & (xs[:-1] < xs[1:])
            if not valid.any():
                continue
            if onehot is not None:
                cum = np.cumsum(onehot[order], axis=0)
                left = cum[:-1]
                right = cum[-1] - left
                score = (nl * self._impurity_counts(left, nl) + nr * self._impurity_counts(right, nr)) / n
            else:
                ys = y[order]
                cs, cs2 = np.cumsum(ys), np.cumsum(ys * ys)
                ls, ls2 = cs[:-1], cs2[:-1]
                rs, rs2 = cs[-1] - ls, cs2[-1] - ls2
                score = ((ls2 - ls * ls / nl) + (rs2 - rs * rs / nr)) / n
            score = np.where(valid, score, np.inf)
            i = int(np.argmin(score))
            if score[i] < best[0]:
                best = (float(score[i]), int(f), float((xs[i] + xs[i + 1]) / 2.0))
        return best

    def fit(self, x: np.ndarray, y: np.ndarray) -> "_Tree":
        feature, threshold, left, right, value, n_samples, impurity = [], [], [], [], [], [], []
        self.n_features = x.shape[1]
        importances = np.zeros(x.shape[1])
        eye = np.eye(self.n_classes) if self.n_classes is not None else None

        def new_node(idx: np.ndarray) -> int:
            v, imp = self._node_value(y[idx])
            feature.append(-1)
            threshold.append(0.0)
            left.append(-1)
            right.append(-1)
            value.append(v)
            n_samples.append(len(idx))
            impurity.append(imp)
            return len(feature) - 1

        root = new_node(np.arange(len(y)))
        stack = [(root, np.arange(len(y)), 0)]
        while stack:
            node, idx, depth = stack.pop()
            imp = impurity[node]
            if depth >= self.max_depth or len(idx) < self.min_samples_split or imp <= 1e-12:
                continue
            xn, yn = x[idx], y[idx]
            score, f, thr = self._best_split(xn, yn, eye[yn] if eye is not None else None)
            if f < 0 or score >= imp - 1e-12:
                continue
            mask = xn[:, f] <= thr
            li, ri = idx[mask], idx[~mask]
            importances[f] += len(idx) * (imp - score)
            feature[node], threshold[node] = f, thr
            left[node] = new_node(li)
            right[node] = new_node(ri)
            stack.append((left[node], li, depth + 1))
            stack.append((right[node], ri, depth + 1))
        self.feature = np.array(feature)
        self.threshold = np.array(threshold)
        self.left = np.array(left)
        self.right = np.array(right)
        self.value = np.array(value)
        self.n_node_samples = np.array(n_samples)
        self.importances = importances
        return self

    def apply(self, x: np.ndarray) -> np.ndarray:
        node = np.zeros(len(x), dtype=np.int64)
        active = np.flatnonzero(self.feature[node] >= 0)
        while active.size:
            nd = node[active]
            go_left = x[active, self.feature[nd]] <= self.threshold[nd]
            node[active] = np.where(go_left, self.left[nd], self.right[nd])
            active = active[self.feature[node[active]] >= 0]
        return node

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.value[self.apply(x)]

    @property
    def depth(self) -> int:
        depths = np.zeros(len(self.feature), dtype=np.int64)
        for i in range(len(self.feature)):
            if self.feature[i] >= 0:
                depths[self.left[i]] = depths[self.right[i]] = depths[i] + 1
        return int(depths.max())


class _TreeEstimator(BaseEstimator):
    _classifier = False

    def __init__(self, criterion: str = "gini", max_depth: Optional[int] = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, max_features: MaxFeatures = None,
                 random_state: Optional[int] = None) -> None:
        self.criterion, self.max_depth = criterion, max_depth
        self.min_samples_split, self.min_samples_leaf = min_samples_split, min_samples_leaf
        self.max_features, self.random_state = max_features, random_state

    def _make_tree(self, rng: np.random.Generator, n_classes: Optional[int]) -> _Tree:
        crit = self.criterion if self._classifier else "squared_error"
        return _Tree(crit, self.max_depth, self.min_samples_split, self.min_samples_leaf, self.max_features, rng,
                     n_classes)

    @property
    def feature_importances_(self) -> np.ndarray:
        self._check_fitted("tree_")
        imp = self.tree_.importances
        return imp / imp.sum() if imp.sum() > 0 else imp

    def get_depth(self) -> int:
        return self.tree_.depth


class DecisionTreeClassifier(_TreeEstimator, ClassifierMixin):
    _classifier = True

    def fit(self, x: Any, y: Any) -> "DecisionTreeClassifier":
        xa = check_array(x)
        self.classes_, yi = np.unique(check_target(y), return_inverse=True)
        rng = np.random.default_rng(self.random_state)
        self.tree_ = self._make_tree(rng, len(self.classes_)).fit(xa, yi)
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        self._check_fitted("tree_")
        return self.tree_.predict(check_array(x))

    def predict(self, x: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(1)]


class DecisionTreeRegressor(_TreeEstimator, RegressorMixin):
    def __init__(self, max_depth: Optional[int] = None, min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: MaxFeatures = None, random_state: Optional[int] = None) -> None:
        super().__init__("squared_error", max_depth, min_samples_split, min_samples_leaf, max_features, random_state)

    @classmethod
    def _param_names(cls) -> list[str]:
        return ["max_depth", "min_samples_split", "min_samples_leaf", "max_features", "random_state"]

    def fit(self, x: Any, y: Any) -> "DecisionTreeRegressor":
        rng = np.random.default_rng(self.random_state)
        self.tree_ = self._make_tree(rng, None).fit(check_array(x), check_target(y).astype(np.float64))
        return self

    def predict(self, x: Any) -> np.ndarray:
        self._check_fitted("tree_")
        return self.tree_.predict(check_array(x))[:, 0]


class _Forest(BaseEstimator):
    _classifier = False

    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, max_features: MaxFeatures = "sqrt", bootstrap: bool = True,
                 random_state: Optional[int] = None) -> None:
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.min_samples_split, self.min_samples_leaf = min_samples_split, min_samples_leaf
        self.max_features, self.bootstrap, self.random_state = max_features, bootstrap, random_state

    def _fit_trees(self, x: np.ndarray, y: np.ndarray, n_classes: Optional[int]) -> None:
        rng = np.random.default_rng(self.random_state)
        crit = "gini" if self._classifier else "squared_error"
        self.estimators_ = []
        n = len(x)
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n) if self.bootstrap else np.arange(n)
            tree = _Tree(crit, self.max_depth, self.min_samples_split, self.min_samples_leaf, self.max_features,
                         np.random.default_rng(rng.integers(2 ** 63)), n_classes)
            self.estimators_.append(tree.fit(x[idx], y[idx]))

    @property
    def feature_importances_(self) -> np.ndarray:
        imp = np.mean([t.importances / max(t.importances.sum(), 1e-12) for t in self.estimators_], axis=0)
        return imp / imp.sum() if imp.sum() > 0 else imp


class RandomForestClassifier(_Forest, ClassifierMixin):
    _classifier = True

    def fit(self, x: Any, y: Any) -> "RandomForestClassifier":
        xa = check_array(x)
        self.classes_, yi = np.unique(check_target(y), return_inverse=True)
        self._fit_trees(xa, yi, len(self.classes_))
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        self._check_fitted("estimators_")
        xa = check_array(x)
        return np.mean([t.predict(xa) for t in self.estimators_], axis=0)

    def predict(self, x: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(1)]


class RandomForestRegressor(_Forest, RegressorMixin):
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, max_features: MaxFeatures = 1.0, bootstrap: bool = True,
                 random_state: Optional[int] = None) -> None:
        super().__init__(n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features, bootstrap,
                         random_state)

    def fit(self, x: Any, y: Any) -> "RandomForestRegressor":
        self._fit_trees(check_array(x), check_target(y).astype(np.float64), None)
        return self

    def predict(self, x: Any) -> np.ndarray:
        self._check_fitted("estimators_")
        xa = check_array(x)
        return np.mean([t.predict(xa)[:, 0] for t in self.estimators_], axis=0)


class GradientBoostingRegressor(BaseEstimator, RegressorMixin):
    """Least-squares gradient boosting with shallow regression trees."""

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3,
                 min_samples_leaf: int = 1, subsample: float = 1.0, random_state: Optional[int] = None) -> None:
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth
        self.min_samples_leaf, self.subsample, self.random_state = min_samples_leaf, subsample, random_state

    def fit(self, x: Any, y: Any) -> "GradientBoostingRegressor":
        xa, ya = check_array(x), check_target(y).astype(np.float64)
        rng = np.random.default_rng(self.random_state)
        self.init_ = float(ya.mean())
        pred = np.full(len(ya), self.init_)
        self.estimators_ = []
        self.train_score_ = []
        for _ in range(self.n_estimators):
            idx = rng.choice(len(ya), size=max(1, int(self.subsample * len(ya))), replace=False) \
                if self.subsample < 1.0 else np.arange(len(ya))
            resid = ya - pred
            tree = _Tree("squared_error", self.max_depth, 2, self.min_samples_leaf, None, rng, None)
            tree.fit(xa[idx], resid[idx])
            pred += self.learning_rate * tree.predict(xa)[:, 0]
            self.estimators_.append(tree)
            self.train_score_.append(float(((ya - pred) ** 2).mean()))
        return self

    def predict(self, x: Any) -> np.ndarray:
        self._check_fitted("estimators_")
        xa = check_array(x)
        out = np.full(len(xa), self.init_)
        for t in self.estimators_:
            out += self.learning_rate * t.predict(xa)[:, 0]
        return out


class GradientBoostingClassifier(BaseEstimator, ClassifierMixin):
    """Gradient boosting with log-loss (binary or multinomial) and Newton leaf updates."""

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3,
                 min_samples_leaf: int = 1, subsample: float = 1.0, random_state: Optional[int] = None) -> None:
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth
        self.min_samples_leaf, self.subsample, self.random_state = min_samples_leaf, subsample, random_state

    @staticmethod
    def _softmax(f: np.ndarray) -> np.ndarray:
        e = np.exp(f - f.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def fit(self, x: Any, y: Any) -> "GradientBoostingClassifier":
        xa = check_array(x)
        self.classes_, yi = np.unique(check_target(y), return_inverse=True)
        k = len(self.classes_)
        rng = np.random.default_rng(self.random_state)
        n = len(yi)
        prior = np.clip(np.bincount(yi, minlength=k) / n, 1e-12, 1.0)
        self._binary = k == 2
        kk = 1 if self._binary else k
        if self._binary:
            self.init_ = np.array([math.log(prior[1] / prior[0])])
        else:
            self.init_ = np.log(prior)
        f = np.tile(self.init_, (n, 1))
        onehot = np.eye(k)[yi]
        self.estimators_: list[list[_Tree]] = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=max(1, int(self.subsample * n)), replace=False) \
                if self.subsample < 1.0 else np.arange(n)
            if self._binary:
                p = 1.0 / (1.0 + np.exp(-f[:, 0]))
                resid = [(yi - p)]
                hess = [p * (1 - p)]
            else:
                p = self._softmax(f)
                resid = [onehot[:, j] - p[:, j] for j in range(k)]
                hess = [p[:, j] * (1 - p[:, j]) for j in range(k)]
            stage = []
            for j in range(kk):
                tree = _Tree("squared_error", self.max_depth, 2, self.min_samples_leaf, None, rng, None)
                tree.fit(xa[idx], resid[j][idx])
                leaves = tree.apply(xa[idx])
                num = np.bincount(leaves, weights=resid[j][idx], minlength=len(tree.feature))
                den = np.bincount(leaves, weights=hess[j][idx], minlength=len(tree.feature))
                scale = 1.0 if self._binary else (k - 1) / k
                tree.value = (scale * num / np.maximum(den, 1e-12))[:, None]
                f[:, j] += self.learning_rate * tree.predict(xa)[:, 0]
                stage.append(tree)
            self.estimators_.append(stage)
        return self

    def decision_function(self, x: Any) -> np.ndarray:
        self._check_fitted("estimators_")
        xa = check_array(x)
        f = np.tile(self.init_, (len(xa), 1))
        for stage in self.estimators_:
            for j, t in enumerate(stage):
                f[:, j] += self.learning_rate * t.predict(xa)[:, 0]
        return f

    def predict_proba(self, x: Any) -> np.ndarray:
        f = self.decision_function(x)
        if self._binary:
            p = 1.0 / (1.0 + np.exp(-f[:, 0]))
            return np.stack([1 - p, p], 1)
        return self._softmax(f)

    def predict(self, x: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(1)]
