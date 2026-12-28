"""Preprocessing, splitting and model-selection utilities."""

from __future__ import annotations

import itertools
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from .base import BaseEstimator, TransformerMixin, check_array, check_target, clone

__all__ = ["StandardScaler", "MinMaxScaler", "RobustScaler", "SimpleImputer", "ColumnTransformer", "LabelEncoder",
           "OneHotEncoder", "PolynomialFeatures", "train_test_split", "KFold", "StratifiedKFold", "cross_val_score",
           "Pipeline", "GridSearchCV"]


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


class RobustScaler(BaseEstimator, TransformerMixin):
    """Subtract the median and divide by the range between two percentiles, so outliers do not set the scale."""

    def __init__(self, quantile_range: tuple[float, float] = (25.0, 75.0)) -> None:
        self.quantile_range = quantile_range

    def fit(self, x: Any, y: Any = None) -> "RobustScaler":
        a = check_array(x)
        lo, hi = self.quantile_range
        if not 0 <= lo < hi <= 100:
            raise ValueError(f"quantile_range must be 0 <= low < high <= 100, got {self.quantile_range}")
        low, self.center_, high = np.percentile(a, [lo, 50, hi], axis=0)
        self.scale_ = np.where(high > low, high - low, 1.0)
        return self

    def transform(self, x: Any) -> np.ndarray:
        self._check_fitted("scale_")
        return (check_array(x) - self.center_) / self.scale_

    def inverse_transform(self, x: Any) -> np.ndarray:
        return check_array(x) * self.scale_ + self.center_


def _table(x: Any) -> np.ndarray:
    a = np.asarray(x.numpy() if hasattr(x, "numpy") else x)
    a = a.reshape(-1, 1) if a.ndim == 1 else a
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {a.shape}")
    return a


class SimpleImputer(BaseEstimator, TransformerMixin):
    """Fill missing values (NaN, or None in object arrays) column by column.

    ``strategy``: ``"mean"``, ``"median"``, ``"most_frequent"`` or ``"constant"`` (``fill_value``); the last two also
    take text. ``add_indicator`` appends one 0/1 column for every column that had missing values in ``fit``.
    """

    def __init__(self, strategy: str = "mean", fill_value: Any = 0, add_indicator: bool = False) -> None:
        self.strategy, self.fill_value, self.add_indicator = strategy, fill_value, add_indicator

    def _read(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
        a = _table(x)
        if self.strategy in ("mean", "median") or a.dtype.kind in "iub":
            a = a.astype(np.float64)
        if a.dtype.kind == "f":
            return a, np.isnan(a)
        return a, np.array([[v is None or v != v for v in row] for row in a.tolist()], dtype=bool).reshape(a.shape)

    def fit(self, x: Any, y: Any = None) -> "SimpleImputer":
        if self.strategy not in ("mean", "median", "most_frequent", "constant"):
            raise ValueError(f"strategy must be 'mean', 'median', 'most_frequent' or 'constant', got {self.strategy!r}")
        a, missing = self._read(x)
        self.statistics_ = []
        for j in range(a.shape[1]):
            col = a[~missing[:, j], j]
            if self.strategy == "constant":
                self.statistics_.append(self.fill_value)
            elif not len(col):
                raise ValueError(f"column {j} has only missing values: drop it or use strategy='constant'")
            elif self.strategy == "most_frequent":
                values, n = np.unique(col, return_counts=True)
                self.statistics_.append(values[np.argmax(n)])
            else:
                self.statistics_.append(float(np.mean(col) if self.strategy == "mean" else np.median(col)))
        self.indicator_ = np.flatnonzero(missing.any(axis=0))
        return self

    def transform(self, x: Any) -> np.ndarray:
        self._check_fitted("statistics_")
        a, missing = self._read(x)
        if a.shape[1] != len(self.statistics_):
            raise ValueError(f"fitted on {len(self.statistics_)} columns, got {a.shape[1]}")
        if a.dtype.kind in "US" and missing.any():
            a = a.astype(object)
        a = a.copy()
        for j, value in enumerate(self.statistics_):
            if missing[:, j].any():
                a[missing[:, j], j] = value
        return np.concatenate([a, missing[:, self.indicator_]], axis=1) if self.add_indicator else a


class ColumnTransformer(BaseEstimator, TransformerMixin):
    """Different preprocessing for different columns, side by side::

        ColumnTransformer([("numbers", StandardScaler(), [0, 1]), ("text", OneHotEncoder(), [2])])

    Each entry is ``(name, transformer, columns)``; the transformer may be ``"passthrough"`` or ``"drop"``. Columns are
    positions, or names for a pandas data frame. ``remainder`` says what happens to the columns that are not named.
    """

    def __init__(self, transformers: Sequence[tuple[str, Any, Any]], remainder: str = "drop") -> None:
        self.transformers, self.remainder = transformers, remainder

    @staticmethod
    def _positions(x: Any, columns: Any, width: int) -> list:
        if isinstance(columns, slice):
            return list(range(width))[columns]
        columns = [columns] if isinstance(columns, (str, int, np.integer)) else list(columns)
        names = list(getattr(x, "columns", []))
        out = []
        for c in columns:
            if isinstance(c, str):
                if c not in names:
                    raise ValueError(f"no column named {c!r}" + ("" if names else ": names need a data frame"))
                c = names.index(c)
            if not -width <= c < width:
                raise ValueError(f"column {c} does not exist: there are {width}")
            out.append(int(c) % width)
        return out

    def _run(self, x: Any, y: Any, fit: bool) -> np.ndarray:
        a = _table(x)
        if fit:
            if self.remainder not in ("drop", "passthrough"):
                raise ValueError(f"remainder must be 'drop' or 'passthrough', got {self.remainder!r}")
            self.transformers_ = [(n, t if isinstance(t, str) else clone(t), self._positions(x, c, a.shape[1]))
                                  for n, t, c in self.transformers]
            wrong = [t for _, t, _ in self.transformers_ if isinstance(t, str) and t not in ("drop", "passthrough")]
            if wrong:
                raise ValueError(f"a transformer is an estimator, 'drop' or 'passthrough', got {wrong[0]!r}")
            used = {c for _, _, columns in self.transformers_ for c in columns}
            rest = [c for c in range(a.shape[1]) if c not in used]
            if rest and self.remainder == "passthrough":
                self.transformers_.append(("remainder", "passthrough", rest))
            self.n_features_in_ = a.shape[1]
        elif a.shape[1] != self.n_features_in_:
            raise ValueError(f"fitted on {self.n_features_in_} columns, got {a.shape[1]}")
        parts = []
        for _, t, columns in self.transformers_:
            if isinstance(t, str):
                if t == "passthrough":
                    parts.append(a[:, columns])
            elif columns:
                parts.append(_table(t.fit_transform(a[:, columns], y) if fit else t.transform(a[:, columns])))
        if not parts:
            raise ValueError("no columns are left")
        out = np.concatenate(parts, axis=1)
        if out.dtype == object:  # numbers taken out of a mixed table
            try:
                return out.astype(np.float64)
            except (TypeError, ValueError):
                pass
        return out

    def fit(self, x: Any, y: Any = None) -> "ColumnTransformer":
        self._run(x, y, True)
        return self

    def fit_transform(self, x: Any, y: Any = None) -> np.ndarray:
        return self._run(x, y, True)

    def transform(self, x: Any) -> np.ndarray:
        self._check_fitted("transformers_")
        return self._run(x, None, False)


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

    def fit_transform(self, x: Any, y: Any = None) -> Any:
        return self.steps[-1][1].fit_transform(self._transform(x, True, y), y)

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
