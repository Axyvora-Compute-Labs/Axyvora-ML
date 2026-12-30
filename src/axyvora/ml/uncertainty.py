"""Predictions that say how sure they are: conformal prediction, calibrated probabilities, Gaussian processes."""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import numpy as np

from .._tensor import Parameter
from ..optim import LBFGS
from .base import BaseEstimator, ClassifierMixin, RegressorMixin, check_array, check_target, clone
from .preprocessing import StratifiedKFold, train_test_split

__all__ = ["ConformalRegressor", "ConformalClassifier", "IsotonicRegression", "CalibratedClassifier",
           "GaussianProcessRegressor"]


def _array(x: Any) -> np.ndarray:
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x)


# -- conformal prediction ------------------------------------------------------------------------------ #
class _Conformal(BaseEstimator):
    def _split(self, x: Any, y: Any, stratify: bool) -> list:
        self._level(self.alpha)
        x, y = _array(x), check_target(y)
        if len(x) != len(y):
            raise ValueError(f"x has {len(x)} rows and y has {len(y)}")
        return train_test_split(x, y, test_size=float(self.calibration_size), random_state=self.random_state,
                                stratify=y if stratify else None)

    @staticmethod
    def _level(alpha: float) -> float:
        if not 0 < alpha < 1:
            raise ValueError(f"alpha, the share of misses, must be between 0 and 1, got {alpha}")
        return float(alpha)

    def _quantile(self, alpha: Optional[float]) -> float:
        """The ``ceil((n + 1)(1 - alpha))``-th smallest calibration score: infinite when there are too few."""
        self._check_fitted("scores_")
        alpha = self._level(self.alpha if alpha is None else alpha)
        k = math.ceil((len(self.scores_) + 1) * (1 - alpha) - 1e-9)
        return float(self.scores_[k - 1]) if k <= len(self.scores_) else math.inf


class ConformalRegressor(_Conformal, RegressorMixin):
    """Prediction intervals that contain the truth with probability at least ``1 - alpha``, around any regressor.

    Split conformal prediction: the estimator is trained on one part of the data, and its errors on the rest
    (``calibration_size``) set the width. The guarantee holds for any estimator and distribution, on average over new
    rows, if they are exchangeable with the calibration rows (not for drifting data or time series).

    With ``estimator=(low, high)``, two regressors of a low and a high quantile (for example
    ``HistGradientBoostingRegressor(loss="quantile", quantile=0.05)``), the width follows the noise of each
    row (conformalized quantile regression) and ``predict`` returns the middle.
    """

    def __init__(self, estimator: Any, alpha: float = 0.1, calibration_size: float = 0.25,
                 random_state: Optional[int] = None) -> None:
        self.estimator, self.alpha, self.calibration_size = estimator, alpha, calibration_size
        self.random_state = random_state

    def fit(self, x: Any, y: Any) -> "ConformalRegressor":
        x_train, x_cal, y_train, y_cal = self._split(x, y, False)
        pair = isinstance(self.estimator, (tuple, list))
        if pair and len(self.estimator) != 2:
            raise ValueError("estimator is one regressor or a pair (low, high)")
        self.estimators_ = [clone(e).fit(x_train, y_train) for e in (self.estimator if pair else [self.estimator])]
        low, high = self._band(x_cal)
        self.scores_ = np.sort(np.maximum(low - y_cal, y_cal - high))
        return self

    def _band(self, x: Any) -> tuple:
        out = [np.asarray(e.predict(x), dtype=np.float64) for e in self.estimators_]
        return np.minimum(out[0], out[-1]), np.maximum(out[0], out[-1])

    def predict(self, x: Any) -> np.ndarray:
        self._check_fitted("scores_")
        low, high = self._band(_array(x))
        return low + (high - low) / 2

    def predict_interval(self, x: Any, alpha: Optional[float] = None) -> np.ndarray:
        """``(rows, 2)``: lower and upper ends; infinite if the calibration set is too small for ``alpha``."""
        q = self._quantile(alpha)
        low, high = self._band(_array(x))
        middle = low + (high - low) / 2  # a negative q can make a band shrink past its middle
        return np.stack([np.minimum(low - q, middle), np.maximum(high + q, middle)], axis=1)


class ConformalClassifier(_Conformal, ClassifierMixin):
    """Sets of classes that contain the true one with probability at least ``1 - alpha``, around any classifier.

    ``method="lac"`` gives the smallest sets on average (they can be empty where nothing fits); ``"aps"`` gives
    larger sets on hard rows, never empty. See :class:`ConformalRegressor` for the guarantee and its condition.
    """

    def __init__(self, estimator: Any, alpha: float = 0.1, method: str = "lac", calibration_size: float = 0.25,
                 random_state: Optional[int] = None) -> None:
        self.estimator, self.alpha, self.method = estimator, alpha, method
        self.calibration_size, self.random_state = calibration_size, random_state

    def fit(self, x: Any, y: Any) -> "ConformalClassifier":
        if self.method not in ("lac", "aps"):
            raise ValueError(f"method must be 'lac' or 'aps', got {self.method!r}")
        x_train, x_cal, y_train, y_cal = self._split(x, y, True)
        self.estimator_ = clone(self.estimator).fit(x_train, y_train)
        self.classes_ = self.estimator_.classes_
        known = np.isin(y_cal, self.classes_)
        if not known.all():
            raise ValueError(f"class {y_cal[~known][0]!r} has too few rows to train and calibrate")
        s = self._scores(self.estimator_.predict_proba(x_cal))
        self.scores_ = np.sort(s[np.arange(len(s)), np.searchsorted(self.classes_, y_cal)])
        return self

    def _scores(self, p: np.ndarray) -> np.ndarray:
        if self.method == "lac":
            return 1 - p
        order = np.argsort(-p, axis=1, kind="stable")
        out = np.empty_like(p)
        np.put_along_axis(out, order, np.cumsum(np.take_along_axis(p, order, 1), axis=1), axis=1)
        return out

    def predict_set(self, x: Any, alpha: Optional[float] = None) -> np.ndarray:
        """``(rows, classes)`` booleans, in the order of ``classes_``."""
        q = self._quantile(alpha)
        p = self.estimator_.predict_proba(_array(x))
        out = self._scores(p) <= q
        if self.method == "aps":
            out[np.arange(len(p)), p.argmax(axis=1)] = True
        return out

    def predict_proba(self, x: Any) -> np.ndarray:
        self._check_fitted("scores_")
        return self.estimator_.predict_proba(_array(x))

    def predict(self, x: Any) -> np.ndarray:
        self._check_fitted("scores_")
        return self.estimator_.predict(_array(x))


# -- calibration --------------------------------------------------------------------------------------- #
class IsotonicRegression(BaseEstimator, RegressorMixin):
    """The non-decreasing (or non-increasing) function closest to the data, by least squares.

    Between the training points it interpolates; outside them it stays at the end values.
    """

    def __init__(self, increasing: bool = True) -> None:
        self.increasing = increasing

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> "IsotonicRegression":
        x, y = check_array(_array(x).reshape(-1), 1), check_array(_array(y).reshape(-1), 1)
        w = np.ones(len(x)) if sample_weight is None else check_array(sample_weight, 1)
        if not len(x) == len(y) == len(w) or not len(x) or (w <= 0).any():
            raise ValueError("x, y and sample_weight need the same length, and weights above 0")
        points, at = np.unique(x, return_inverse=True)
        weight = np.bincount(at.reshape(-1), w)
        mean = np.bincount(at.reshape(-1), w * y) / weight
        if not self.increasing:
            mean = -mean
        blocks: list = []  # pool adjacent violators: [mean, weight, points]
        for m, v in zip(mean.tolist(), weight.tolist()):
            blocks.append([m, v, 1])
            while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
                m2, v2, n2 = blocks.pop()
                m1, v1, n1 = blocks[-1]
                blocks[-1] = [(m1 * v1 + m2 * v2) / (v1 + v2), v1 + v2, n1 + n2]
        fitted = np.repeat([b[0] for b in blocks], [b[2] for b in blocks])
        self.x_, self.y_ = points, fitted if self.increasing else -fitted
        return self

    def predict(self, x: Any) -> np.ndarray:
        self._check_fitted("x_")
        return np.interp(check_array(_array(x).reshape(-1), 1), self.x_, self.y_)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


class _Sigmoid:
    """Platt scaling: ``1 / (1 + exp(-(a z + b)))`` with Platt's smoothed targets, by Newton's method."""

    def fit(self, z: np.ndarray, y: np.ndarray) -> "_Sigmoid":
        pos, neg = y.sum(), len(y) - y.sum()
        t = np.where(y > 0, (pos + 1) / (pos + 2), 1 / (neg + 2))
        a = np.stack([z, np.ones_like(z)], axis=1)
        self.w = np.array([0.0, math.log((pos + 1) / (neg + 1))])

        def loss(w: np.ndarray) -> float:
            f = a @ w
            return float((np.logaddexp(0, f) - t * f).sum())

        for _ in range(100):
            p = self._p(a @ self.w)
            g = a.T @ (p - t)
            if np.abs(g).max() < 1e-9 * len(z):
                break
            step = np.linalg.solve((a * (p * (1 - p))[:, None]).T @ a + 1e-10 * np.eye(2), g)
            now, size = loss(self.w), 1.0
            while loss(self.w - size * step) > now and size > 1e-6:
                size /= 2
            self.w = self.w - size * step
        return self

    @staticmethod
    def _p(f: np.ndarray) -> np.ndarray:
        return np.exp(-np.logaddexp(0, -f))

    def predict(self, z: np.ndarray) -> np.ndarray:
        return self._p(self.w[0] * z + self.w[1])


class CalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Make the probabilities of a classifier match how often it is right.

    The calibration is learnt from predictions for rows the classifier was not trained on (``cv`` stratified folds);
    the classifier is then trained on all rows. ``method``: ``"sigmoid"`` (Platt; little data), ``"isotonic"`` (any
    monotonic shape; from about 1,000 rows) or ``"temperature"`` (one number; keeps the predicted class). Measure
    the effect with ``metrics.calibration_error`` and ``metrics.brier_score``.
    """

    def __init__(self, estimator: Any, method: str = "sigmoid", cv: int = 5,
                 random_state: Optional[int] = None) -> None:
        self.estimator, self.method, self.cv, self.random_state = estimator, method, cv, random_state

    def fit(self, x: Any, y: Any) -> "CalibratedClassifier":
        if self.method not in ("sigmoid", "isotonic", "temperature"):
            raise ValueError(f"method must be 'sigmoid', 'isotonic' or 'temperature', got {self.method!r}")
        x, y = _array(x), check_target(y)
        self.classes_, index = np.unique(y, return_inverse=True)
        index = index.reshape(-1)
        k = len(self.classes_)
        if k < 2 or np.bincount(index).min() < self.cv or self.cv < 2:
            raise ValueError(f"need at least two classes, with at least cv={self.cv} (2 or more) rows each")
        p = np.empty((len(x), k))
        for train, test in StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state).split(x, y):
            p[test] = clone(self.estimator).fit(x[train], y[train]).predict_proba(x[test])
        self.estimator_ = clone(self.estimator).fit(x, y)
        if self.method == "temperature":
            z = np.log(np.clip(p, 1e-12, 1))
            grid = np.linspace(-3, 3, 61)  # of log T; the loss is convex in 1 / T, so it has one minimum
            for _ in range(6):
                losses = [-np.mean(self._scaled(z, math.exp(t))[np.arange(len(z)), index]) for t in grid]
                at = int(np.argmin(losses))
                grid = np.linspace(grid[max(at - 1, 0)], grid[min(at + 1, len(grid) - 1)], 21)
            self.temperature_ = math.exp(grid[len(grid) // 2])
        else:
            make = _Sigmoid if self.method == "sigmoid" else IsotonicRegression
            self.calibrators_ = [make().fit(self._score(p[:, c]), (index == c).astype(np.float64))
                                 for c in ([1] if k == 2 else range(k))]
        return self

    def _score(self, p: np.ndarray) -> np.ndarray:
        return _logit(p) if self.method == "sigmoid" else p

    @staticmethod
    def _scaled(z: np.ndarray, t: float) -> np.ndarray:
        z = z / t
        z = z - z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    def predict_proba(self, x: Any) -> np.ndarray:
        self._check_fitted("estimator_")
        p = np.asarray(self.estimator_.predict_proba(_array(x)), dtype=np.float64)
        if self.method == "temperature":
            return np.exp(self._scaled(np.log(np.clip(p, 1e-12, 1)), self.temperature_))
        if len(self.classes_) == 2:
            one = self.calibrators_[0].predict(self._score(p[:, 1]))
            return np.stack([1 - one, one], axis=1)
        q = np.stack([c.predict(self._score(p[:, j])) for j, c in enumerate(self.calibrators_)], axis=1)
        total = q.sum(axis=1, keepdims=True)
        return np.where(total > 0, q / np.where(total > 0, total, 1), 1 / q.shape[1])

    def predict(self, x: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


# -- Gaussian processes -------------------------------------------------------------------------------- #
class GaussianProcessRegressor(BaseEstimator, RegressorMixin):
    """Exact Gaussian process regression: a prediction with a standard deviation for every point.

    ``kernel`` is ``"rbf"`` (very smooth), ``"matern52"`` or ``"matern32"`` (rougher). ``length_scale`` is one number
    or one per feature (those of irrelevant features grow). The amplitude, the length scales and the noise
    variance are starting values: ``fit`` maximises the marginal likelihood over them, from ``n_restarts`` more random
    starts if asked, unless ``optimize=False``. The time grows with the cube of the rows: for up to a few thousand.
    """

    def __init__(self, kernel: str = "rbf", length_scale: Union[float, Any] = 1.0, amplitude: float = 1.0,
                 noise: float = 1e-2, optimize: bool = True, normalize_y: bool = True, n_restarts: int = 0,
                 random_state: Optional[int] = None) -> None:
        self.kernel, self.length_scale, self.amplitude, self.noise = kernel, length_scale, amplitude, noise
        self.optimize, self.normalize_y, self.n_restarts = optimize, normalize_y, n_restarts
        self.random_state = random_state

    def _k(self, sq: np.ndarray) -> tuple:
        """The kernel at squared scaled distances, and ``-2 dk/dsq``."""
        if self.kernel == "rbf":
            k = np.exp(-0.5 * sq)
            return k, k
        r = np.sqrt((3 if self.kernel == "matern32" else 5) * sq)
        e = np.exp(-r)
        return ((1 + r) * e, 3 * e) if self.kernel == "matern32" else ((1 + r + r * r / 3) * e, 5 / 3 * (1 + r) * e)

    @staticmethod
    def _sq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0)

    def _likelihood(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray, grad: bool = True) -> tuple:
        """Log marginal likelihood at ``theta = log(amplitude**2, noise, length scales)``, and its gradient."""
        n = len(x)
        s2, noise, ls = math.exp(theta[0]), math.exp(theta[1]), np.exp(theta[2:])
        z = x / ls
        sq = self._sq(z, z)
        np.fill_diagonal(sq, 0)
        k, slope = self._k(sq)
        chol = np.linalg.cholesky(s2 * k + (noise + 1e-10 * s2) * np.eye(n))
        half = np.linalg.solve(chol, np.eye(n))
        inv = half.T @ half
        alpha = inv @ y
        value = float(-0.5 * y @ alpha - np.log(np.diag(chol)).sum() - 0.5 * n * math.log(2 * math.pi))
        if not grad:
            return value, chol, alpha
        q = np.outer(alpha, alpha) - inv
        qs = s2 * q * slope
        g = np.empty_like(theta)
        g[0], g[1] = 0.5 * s2 * (q * k).sum(), 0.5 * noise * np.trace(q)
        if len(ls) == 1:
            g[2] = 0.5 * (qs * sq).sum()
        else:  # sum_ij qs_ij (z_i - z_j)^2, for every feature
            row = qs.sum(axis=1)
            g[2:] = row @ (z * z) - np.einsum("id,id->d", z, qs @ z)
        return value, g

    def fit(self, x: Any, y: Any) -> "GaussianProcessRegressor":
        if self.kernel not in ("rbf", "matern32", "matern52"):
            raise ValueError(f"kernel must be 'rbf', 'matern32' or 'matern52', got {self.kernel!r}")
        x, y = check_array(x), check_array(check_target(y), 1)
        ls = np.atleast_1d(np.asarray(self.length_scale, dtype=np.float64))
        if len(x) != len(y) or ls.ndim != 1 or len(ls) not in (1, x.shape[1]):
            raise ValueError("need one y per row, and one length_scale or one per feature")
        if self.amplitude <= 0 or self.noise <= 0 or (ls <= 0).any():
            raise ValueError("amplitude, noise and length_scale must be above 0")
        self.y_mean_ = float(y.mean()) if self.normalize_y else 0.0
        self.y_scale_ = (float(y.std()) or 1.0) if self.normalize_y else 1.0
        t = (y - self.y_mean_) / self.y_scale_
        start = np.log(np.concatenate([[self.amplitude ** 2, self.noise], ls]))
        if self.optimize:
            rng = np.random.default_rng(self.random_state)
            starts = [start] + [start + rng.uniform(-2, 2, len(start)) for _ in range(self.n_restarts)]
            start = max((self._maximise(s, x, t) for s in starts), key=lambda r: r[0])[1]
        self.log_marginal_likelihood_, self._chol, self._alpha = self._likelihood(start, x, t, grad=False)
        self.amplitude_, self.noise_ = math.exp(start[0] / 2), math.exp(start[1])
        self.length_scale_ = np.exp(start[2:])
        self._x = x
        return self

    def _maximise(self, start: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple:
        theta = Parameter(start.copy())
        opt = LBFGS([theta], lr=1.0, max_iter=100, tolerance_grad=1e-6, tolerance_change=1e-12,
                    line_search_fn="strong_wolfe")
        best = [-math.inf, start]
        low, high = math.log(1e-10), math.log(1e10)

        def closure() -> Any:
            at = np.clip(theta.numpy(), low, high)
            value, g = self._likelihood(at, x, y)
            if value > best[0]:
                best[:] = [value, at.copy()]
            theta.grad = Parameter(-g)
            return Parameter(np.array(-value))

        opt.step(closure)
        return tuple(best)

    def predict(self, x: Any, return_std: bool = False) -> Any:
        """The mean, and with ``return_std`` the standard deviation of the noise-free function."""
        self._check_fitted("_alpha")
        k = self._cross(x)
        mean = k @ self._alpha * self.y_scale_ + self.y_mean_
        if not return_std:
            return mean
        v = np.linalg.solve(self._chol, k.T)
        return mean, np.sqrt(np.maximum(self.amplitude_ ** 2 - (v * v).sum(axis=0), 0)) * self.y_scale_

    def _cross(self, x: Any) -> np.ndarray:
        x = check_array(x)
        if x.shape[1] != self._x.shape[1]:
            raise ValueError(f"the model was fitted on {self._x.shape[1]} features, got {x.shape[1]}")
        return self.amplitude_ ** 2 * self._k(self._sq(x / self.length_scale_, self._x / self.length_scale_))[0]
