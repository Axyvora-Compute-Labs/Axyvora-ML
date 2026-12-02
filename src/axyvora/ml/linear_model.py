"""Linear models: least squares, ridge, lasso / elastic-net and logistic regression."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .. import ops as _ops
from .._tensor import Parameter, _make
from ..optim.lbfgs import LBFGS
from .base import BaseEstimator, ClassifierMixin, RegressorMixin, check_array, check_target

__all__ = ["LinearRegression", "Ridge", "Lasso", "ElasticNet", "LogisticRegression"]


class _LinearBase(BaseEstimator, RegressorMixin):
    def predict(self, x: Any) -> np.ndarray:
        self._check_fitted("coef_")
        return check_array(x) @ self.coef_.T + self.intercept_

    def _center(self, x: np.ndarray, y: np.ndarray):
        if self.fit_intercept:  # type: ignore[attr-defined]
            xm, ym = x.mean(0), y.mean(0)
            return x - xm, y - ym, xm, ym
        return x, y, np.zeros(x.shape[1]), np.zeros(y.shape[1:]) if y.ndim > 1 else 0.0

    def _finish(self, w: np.ndarray, xm: np.ndarray, ym: Any) -> None:
        self.coef_ = w.T if w.ndim == 2 else w
        self.intercept_ = ym - xm @ w if self.fit_intercept else (np.zeros(w.shape[1]) if w.ndim == 2 else 0.0)  # type: ignore[attr-defined]


class LinearRegression(_LinearBase):
    """Ordinary least squares (via ``lstsq``)."""

    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept = fit_intercept

    def fit(self, x: Any, y: Any) -> "LinearRegression":
        xa, ya = check_array(x), check_target(y).astype(np.float64)
        xc, yc, xm, ym = self._center(xa, ya)
        w = np.linalg.lstsq(xc, yc, rcond=None)[0]
        self._finish(w, xm, ym)
        return self


class Ridge(_LinearBase):
    """L2-regularised least squares: ``||y - Xw||^2 + alpha ||w||^2``."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True) -> None:
        self.alpha, self.fit_intercept = alpha, fit_intercept

    def fit(self, x: Any, y: Any) -> "Ridge":
        xa, ya = check_array(x), check_target(y).astype(np.float64)
        xc, yc, xm, ym = self._center(xa, ya)
        a = xc.T @ xc + self.alpha * np.eye(xc.shape[1])
        w = np.linalg.solve(a, xc.T @ yc)
        self._finish(w, xm, ym)
        return self


class ElasticNet(_LinearBase):
    """``1/(2n) ||y - Xw||^2 + alpha * (l1_ratio ||w||_1 + (1 - l1_ratio)/2 ||w||^2)`` via coordinate descent."""

    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5, fit_intercept: bool = True, max_iter: int = 1000,
                 tol: float = 1e-6) -> None:
        self.alpha, self.l1_ratio, self.fit_intercept = alpha, l1_ratio, fit_intercept
        self.max_iter, self.tol = max_iter, tol

    def fit(self, x: Any, y: Any) -> "ElasticNet":
        xa, ya = check_array(x), check_target(y).astype(np.float64)
        if ya.ndim != 1:
            raise ValueError("ElasticNet/Lasso support a single target")
        xc, yc, xm, ym = self._center(xa, ya)
        n, d = xc.shape
        w = np.zeros(d)
        col_sq = (xc ** 2).sum(0) / n
        l1 = self.alpha * self.l1_ratio
        l2 = self.alpha * (1 - self.l1_ratio)
        resid = yc.copy()
        self.n_iter_ = 0
        for it in range(self.max_iter):
            w_max_change = 0.0
            for j in range(d):
                if col_sq[j] == 0:
                    continue
                old = w[j]
                rho = xc[:, j] @ resid / n + col_sq[j] * old
                new = np.sign(rho) * max(abs(rho) - l1, 0.0) / (col_sq[j] + l2)
                if new != old:
                    resid -= xc[:, j] * (new - old)
                    w[j] = new
                    w_max_change = max(w_max_change, abs(new - old))
            self.n_iter_ = it + 1
            if w_max_change < self.tol:
                break
        self._finish(w, xm, ym)
        return self


class Lasso(ElasticNet):
    """L1-regularised least squares (sparse coefficients)."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True, max_iter: int = 1000, tol: float = 1e-6) -> None:
        super().__init__(alpha, 1.0, fit_intercept, max_iter, tol)

    @classmethod
    def _param_names(cls) -> list[str]:
        return ["alpha", "fit_intercept", "max_iter", "tol"]


class LogisticRegression(BaseEstimator, ClassifierMixin):
    """Multinomial logistic regression with L2 penalty (``C`` = inverse strength).

    Trained with Axyvora autograd + L-BFGS (strong-Wolfe line search).
    """

    def __init__(self, C: float = 1.0, fit_intercept: bool = True, max_iter: int = 200, tol: float = 1e-6) -> None:
        self.C, self.fit_intercept, self.max_iter, self.tol = C, fit_intercept, max_iter, tol

    def fit(self, x: Any, y: Any, sample_weight: Optional[Any] = None) -> "LogisticRegression":
        xa = check_array(x)
        ya = check_target(y)
        self.classes_, yi = np.unique(ya, return_inverse=True)
        k = len(self.classes_)
        if k < 2:
            raise ValueError("need at least two classes")
        n, d = xa.shape
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        W = Parameter(np.zeros((k, d)))
        b = Parameter(np.zeros(k))
        X, Y, S = _make(xa), _make(yi.astype(np.int64)), _make(sw / sw.sum())
        opt = LBFGS([W, b] if self.fit_intercept else [W], lr=1.0, max_iter=self.max_iter,
                    tolerance_grad=self.tol, tolerance_change=1e-12, line_search_fn="strong_wolfe")
        reg = 1.0 / (2.0 * self.C * n)

        def closure():
            opt.zero_grad()
            logits = X @ W.T + (b if self.fit_intercept else 0.0)
            logp = _ops.log_softmax(logits, axis=1)
            nll = -(_ops.take_along_axis(logp, Y.unsqueeze(1), 1).squeeze(1) * S).sum()
            loss = nll + reg * (W * W).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.coef_ = W.numpy().copy()
        self.intercept_ = b.numpy().copy() if self.fit_intercept else np.zeros(k)
        if k == 2:  # report the binary parameterisation like scikit-learn
            self.coef_binary_ = self.coef_[1] - self.coef_[0]
        return self

    def decision_function(self, x: Any) -> np.ndarray:
        self._check_fitted("coef_")
        return check_array(x) @ self.coef_.T + self.intercept_

    def predict_proba(self, x: Any) -> np.ndarray:
        z = self.decision_function(x)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predict_log_proba(self, x: Any) -> np.ndarray:
        return np.log(self.predict_proba(x))

    def predict(self, x: Any) -> np.ndarray:
        return self.classes_[self.decision_function(x).argmax(1)]
