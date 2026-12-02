"""Preprocessing, splitting and model-selection utilities."""

from __future__ import annotations

import itertools
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from .base import BaseEstimator, TransformerMixin, check_array, check_target, clone

__all__ = ["StandardScaler", "MinMaxScaler", "LabelEncoder", "OneHotEncoder", "PolynomialFeatures",
           "train_test_split", "KFold", "StratifiedKFold", "cross_val_score", "Pipeline", "GridSearchCV"]


class StandardScaler(BaseEstimator, TransformerMixin):
    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        self.with_mean, self.with_std = with_mean, with_std

    def fit(self, x: Any, y: Any = None) -> "StandardScaler":
        a = check_array(x)
        self.mean_ = a.mean(0) if self.with_mean else np.zeros(a.shape[1])
        std = a.std(0) if self.with_std else np.ones(a.shape[1])
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, x: Any) -> np.ndarray:
        self._check_fitted("mean_")
        return (check_array(x) - self.mean_) / self.scale_

    def inverse_transform(self, x: Any) -> np.ndarray:
        return check_array(x) * self.scale_ + self.mean_


class MinMaxScaler(BaseEstimator, TransformerMixin):
    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range

    def fit(self, x: Any, y: Any = None) -> "MinMaxScaler":
        a = check_array(x)
        self.data_min_, self.data_max_ = a.min(0), a.max(0)
        rng = self.data_max_ - self.data_min_
        lo, hi = self.feature_range
        self.scale_ = (hi - lo) / np.where(rng > 0, rng, 1.0)
        self.min_ = lo - self.data_min_ * self.scale_
        return self

    def transform(self, x: Any) -> np.ndarray:
        self._check_fitted("scale_")
        return check_array(x) * self.scale_ + self.min_

    def inverse_transform(self, x: Any) -> np.ndarray:
        return (check_array(x) - self.min_) / self.scale_


class LabelEncoder(BaseEstimator):
    def fit(self, y: Any) -> "LabelEncoder":
        self.classes_ = np.unique(check_target(y))
        return self

    def transform(self, y: Any) -> np.ndarray:
        y = check_target(y)
        idx = np.searchsorted(self.classes_, y)
        if np.any(idx >= len(self.classes_)) or np.any(self.classes_[np.minimum(idx, len(self.classes_) - 1)] != y):
            raise ValueError("y contains previously unseen labels")
        return idx.astype(np.int64)

    def fit_transform(self, y: Any) -> np.ndarray:
        return self.fit(y).transform(y)

    def inverse_transform(self, idx: Any) -> np.ndarray:
        return self.classes_[np.asarray(idx)]


class OneHotEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, handle_unknown: str = "error") -> None:
        self.handle_unknown = handle_unknown

    def fit(self, x: Any, y: Any = None) -> "OneHotEncoder":
        a = np.asarray(x.numpy() if hasattr(x, "numpy") else x)
        a = a.reshape(-1, 1) if a.ndim == 1 else a
        self.categories_ = [np.unique(a[:, j]) for j in range(a.shape[1])]
        return self

    def transform(self, x: Any) -> np.ndarray:
        self._check_fitted("categories_")
        a = np.asarray(x.numpy() if hasattr(x, "numpy") else x)
        a = a.reshape(-1, 1) if a.ndim == 1 else a
        cols = []
        for j, cats in enumerate(self.categories_):
            hit = a[:, j][:, None] == cats[None, :]
            if self.handle_unknown == "error" and not hit.any(1).all():
                raise ValueError(f"unknown category in column {j}")
            cols.append(hit.astype(np.float64))
        return np.concatenate(cols, axis=1)


class PolynomialFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, degree: int = 2, include_bias: bool = True) -> None:
        self.degree, self.include_bias = degree, include_bias

    def fit(self, x: Any, y: Any = None) -> "PolynomialFeatures":
        n = check_array(x).shape[1]
        combos: list[tuple[int, ...]] = [()] if self.include_bias else []
        for d in range(1, self.degree + 1):
            combos += list(itertools.combinations_with_replacement(range(n), d))
        self.powers_ = combos
        return self

    def transform(self, x: Any) -> np.ndarray:
        a = check_array(x)
        return np.stack([np.prod(a[:, list(c)], axis=1) if c else np.ones(len(a)) for c in self.powers_], 1)


def train_test_split(*arrays: Any, test_size: float = 0.25, random_state: Optional[int] = None,
                     shuffle: bool = True, stratify: Any = None) -> list:
    """Split arrays into train/test parts: ``X_tr, X_te, y_tr, y_te = train_test_split(X, y)``."""
    n = len(arrays[0])
    n_test = int(np.ceil(test_size * n)) if isinstance(test_size, float) else int(test_size)
    rng = np.random.default_rng(random_state)
    if stratify is not None:
        strat = check_target(stratify)
        test_idx = []
        for c in np.unique(strat):
            idx = np.flatnonzero(strat == c)
            rng.shuffle(idx)
            test_idx.extend(idx[: int(round(len(idx) * n_test / n))])
        test_idx = np.array(sorted(test_idx))
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        rng.shuffle(train_idx)
    else:
        perm = rng.permutation(n) if shuffle else np.arange(n)
        test_idx, train_idx = perm[:n_test], perm[n_test:]
    out = []
    for a in arrays:
        arr = a.numpy() if hasattr(a, "numpy") else np.asarray(a)
        out += [arr[train_idx], arr[test_idx]]
    return out


class KFold:
    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state: Optional[int] = None) -> None:
        self.n_splits, self.shuffle, self.random_state = n_splits, shuffle, random_state

    def split(self, x: Any, y: Any = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(x)
        idx = np.random.default_rng(self.random_state).permutation(n) if self.shuffle else np.arange(n)
        for fold in np.array_split(idx, self.n_splits):
            yield np.setdiff1d(idx, fold), fold


class StratifiedKFold(KFold):
    def split(self, x: Any, y: Any = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        y = check_target(y)
        rng = np.random.default_rng(self.random_state)
        folds: list[list[int]] = [[] for _ in range(self.n_splits)]
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            if self.shuffle:
                rng.shuffle(idx)
            for i, part in enumerate(np.array_split(idx, self.n_splits)):
                folds[i].extend(part.tolist())
        all_idx = np.arange(len(y))
        for f in folds:
            test = np.array(sorted(f), dtype=np.int64)
            yield np.setdiff1d(all_idx, test), test


def cross_val_score(estimator: Any, x: Any, y: Any, cv: Any = 5,
                    scoring: Optional[Callable[[Any, Any], float]] = None) -> np.ndarray:
    xa = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    ya = check_target(y)
    splitter = KFold(cv, shuffle=True, random_state=0) if isinstance(cv, int) else cv
    scores = []
    for tr, te in splitter.split(xa, ya):
        est = clone(estimator).fit(xa[tr], ya[tr])
        scores.append(scoring(ya[te], est.predict(xa[te])) if scoring else est.score(xa[te], ya[te]))
    return np.array(scores)


class Pipeline(BaseEstimator):
    """Chain transformers and a final estimator: ``Pipeline([("scale", StandardScaler()), ("clf", ...)])``."""

    def __init__(self, steps: Sequence[tuple[str, Any]]) -> None:
        self.steps = list(steps)

    def _transform(self, x: Any, fit: bool, y: Any = None) -> Any:
        for _, step in self.steps[:-1]:
            x = step.fit_transform(x, y) if fit else step.transform(x)
        return x

    def fit(self, x: Any, y: Any = None) -> "Pipeline":
        self.steps[-1][1].fit(self._transform(x, True, y), y)
        return self

    def predict(self, x: Any) -> np.ndarray:
        return self.steps[-1][1].predict(self._transform(x, False))

    def predict_proba(self, x: Any) -> np.ndarray:
        return self.steps[-1][1].predict_proba(self._transform(x, False))

    def transform(self, x: Any) -> Any:
        return self.steps[-1][1].transform(self._transform(x, False))

    def score(self, x: Any, y: Any) -> float:
        return self.steps[-1][1].score(self._transform(x, False), y)

    def get_params(self, deep: bool = True) -> dict:
        return {"steps": [(n, clone(s)) for n, s in self.steps]}


class GridSearchCV(BaseEstimator):
    """Exhaustive hyper-parameter search with cross validation."""

    def __init__(self, estimator: Any, param_grid: dict[str, Sequence[Any]], cv: int = 5) -> None:
        self.estimator, self.param_grid, self.cv = estimator, param_grid, cv

    def fit(self, x: Any, y: Any) -> "GridSearchCV":
        keys = list(self.param_grid)
        self.cv_results_ = []
        best = (-np.inf, None)
        for values in itertools.product(*(self.param_grid[k] for k in keys)):
            params = dict(zip(keys, values))
            est = clone(self.estimator).set_params(**params)
            s = float(cross_val_score(est, x, y, cv=self.cv).mean())
            self.cv_results_.append({"params": params, "mean_score": s})
            if s > best[0]:
                best = (s, params)
        self.best_score_, self.best_params_ = best
        self.best_estimator_ = clone(self.estimator).set_params(**self.best_params_).fit(
            x.numpy() if hasattr(x, "numpy") else x, y)
        return self

    def predict(self, x: Any) -> np.ndarray:
        return self.best_estimator_.predict(x)

    def score(self, x: Any, y: Any) -> float:
        return self.best_estimator_.score(x, y)
