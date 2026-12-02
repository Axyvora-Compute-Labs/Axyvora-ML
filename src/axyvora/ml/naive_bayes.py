"""Gaussian naive Bayes."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseEstimator, ClassifierMixin, check_array, check_target

__all__ = ["GaussianNB"]


class GaussianNB(BaseEstimator, ClassifierMixin):
    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing = var_smoothing

    def fit(self, x: Any, y: Any) -> "GaussianNB":
        xa, ya = check_array(x), check_target(y)
        self.classes_ = np.unique(ya)
        eps = self.var_smoothing * xa.var(0).max()
        self.theta_ = np.array([xa[ya == c].mean(0) for c in self.classes_])
        self.var_ = np.array([xa[ya == c].var(0) for c in self.classes_]) + eps
        self.class_prior_ = np.array([(ya == c).mean() for c in self.classes_])
        return self

    def _joint_log_likelihood(self, x: Any) -> np.ndarray:
        self._check_fitted("theta_")
        xa = check_array(x)
        ll = -0.5 * (np.log(2 * np.pi * self.var_)[None].sum(-1)
                     + (((xa[:, None, :] - self.theta_[None]) ** 2) / self.var_[None]).sum(-1))
        return ll + np.log(self.class_prior_)[None]

    def predict_log_proba(self, x: Any) -> np.ndarray:
        jll = self._joint_log_likelihood(x)
        m = jll.max(1, keepdims=True)
        return jll - (m + np.log(np.exp(jll - m).sum(1, keepdims=True)))

    def predict_proba(self, x: Any) -> np.ndarray:
        return np.exp(self.predict_log_proba(x))

    def predict(self, x: Any) -> np.ndarray:
        return self.classes_[self._joint_log_likelihood(x).argmax(1)]
