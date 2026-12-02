"""Dimensionality reduction: PCA."""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np

from .base import BaseEstimator, TransformerMixin, check_array

__all__ = ["PCA"]


class PCA(BaseEstimator, TransformerMixin):
    """Principal component analysis via SVD.

    ``n_components`` may be an int, a float in ``(0, 1)`` (fraction of variance to
    keep) or ``None`` (all components).
    """

    def __init__(self, n_components: Optional[Union[int, float]] = None, whiten: bool = False) -> None:
        self.n_components, self.whiten = n_components, whiten

    def fit(self, x: Any, y: Any = None) -> "PCA":
        xa = check_array(x)
        n, d = xa.shape
        self.mean_ = xa.mean(0)
        u, s, vt = np.linalg.svd(xa - self.mean_, full_matrices=False)
        signs = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(1)])  # deterministic sign convention
        vt *= signs[:, None]
        var = s ** 2 / max(n - 1, 1)
        ratio = var / var.sum() if var.sum() > 0 else np.zeros_like(var)
        k = self.n_components
        if k is None:
            k = min(n, d)
        elif isinstance(k, float) and 0 < k < 1:
            k = int(np.searchsorted(np.cumsum(ratio), k) + 1)
        k = int(k)
        self.n_components_ = k
        self.components_ = vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.singular_values_ = s[:k]
        return self

    def transform(self, x: Any) -> np.ndarray:
        self._check_fitted("components_")
        z = (check_array(x) - self.mean_) @ self.components_.T
        if self.whiten:
            z = z / np.sqrt(np.maximum(self.explained_variance_, 1e-12))
        return z

    def inverse_transform(self, z: Any) -> np.ndarray:
        z = check_array(z)
        if self.whiten:
            z = z * np.sqrt(self.explained_variance_)
        return z @ self.components_ + self.mean_
