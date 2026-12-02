"""Estimator base classes (scikit-learn compatible conventions)."""

from __future__ import annotations

import copy
import inspect
from typing import Any

import numpy as np

from .._tensor import Tensor
from ..metrics import accuracy, r2_score

__all__ = ["BaseEstimator", "ClassifierMixin", "RegressorMixin", "TransformerMixin", "check_array", "clone",
           "NotFittedError"]


class NotFittedError(RuntimeError):
    pass


def check_array(x: Any, ndim: int = 2, dtype: Any = np.float64) -> np.ndarray:
    arr = x.numpy() if isinstance(x, Tensor) else np.asarray(x)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    if ndim == 2 and arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != ndim:
        raise ValueError(f"expected a {ndim}-D array, got shape {arr.shape}")
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ValueError("input contains NaN or infinity")
    return arr


def check_target(y: Any) -> np.ndarray:
    arr = y.numpy() if isinstance(y, Tensor) else np.asarray(y)
    return arr.reshape(-1) if arr.ndim == 2 and arr.shape[1] == 1 else arr


class BaseEstimator:
    """Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments."""

    @classmethod
    def _param_names(cls) -> list[str]:
        sig = inspect.signature(cls.__init__)
        skip = (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        return [name for name, p in sig.parameters.items() if name != "self" and p.kind not in skip]

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self._param_names()}

    def set_params(self, **params: Any) -> "BaseEstimator":
        valid = set(self._param_names())
        for k, v in params.items():
            if k not in valid:
                raise ValueError(f"invalid parameter {k!r} for {type(self).__name__}")
            setattr(self, k, v)
        return self

    def _check_fitted(self, attr: str) -> None:
        if not hasattr(self, attr):
            raise NotFittedError(f"this {type(self).__name__} instance is not fitted yet; call fit() first")

    def __repr__(self) -> str:
        defaults = {k: v.default for k, v in inspect.signature(type(self).__init__).parameters.items()}
        changed = []
        for k, v in self.get_params().items():
            d = defaults.get(k, inspect.Parameter.empty)
            try:
                same = d is not inspect.Parameter.empty and bool(d == v)
            except Exception:  # noqa: BLE001
                same = False
            if not same:
                changed.append(f"{k}={v!r}")
        return f"{type(self).__name__}({', '.join(changed)})"


def clone(est: BaseEstimator) -> BaseEstimator:
    """Unfitted copy with the same hyper-parameters."""
    return type(est)(**copy.deepcopy(est.get_params()))


class ClassifierMixin:
    _estimator_type = "classifier"

    def score(self, x: Any, y: Any) -> float:
        return accuracy(check_target(y), self.predict(x))  # type: ignore[attr-defined]


class RegressorMixin:
    _estimator_type = "regressor"

    def score(self, x: Any, y: Any) -> float:
        return r2_score(check_target(y), self.predict(x))  # type: ignore[attr-defined]


class TransformerMixin:
    def fit_transform(self, x: Any, y: Any = None) -> np.ndarray:
        return self.fit(x, y).transform(x)  # type: ignore[attr-defined]
