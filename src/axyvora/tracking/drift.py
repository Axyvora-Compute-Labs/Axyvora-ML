"""Data-drift detection between a reference sample (e.g. training data) and live data.

Per feature:

* numerical — two-sample **Kolmogorov–Smirnov** test (statistic + p-value) and the
  **population stability index** (PSI, with quantile bins from the reference);
* categorical — **chi-square** test of the category frequencies, PSI over
  categories and the **Jensen–Shannon distance**.

A feature drifts when its p-value is below ``p_threshold`` (Bonferroni-corrected
over features by default) **or** its PSI exceeds ``psi_threshold`` (0.2 is the
usual "significant shift" rule of thumb) by more than chance: a small sample has a high
PSI without any drift, so a chi-square test of the same bins has to agree. Missing values (NaN, None, infinities) are
left out of the KS test and count as a class of their own in the PSI, so a feature that
goes missing in live data is reported as drift. The statistics are implemented here
(no SciPy needed) and tested against SciPy. KS p-values use the asymptotic
Kolmogorov distribution with Stephens' finite-sample correction, which is
accurate for samples of a few dozen or more.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Optional, Sequence

import numpy as np

__all__ = ["ks_2samp", "kolmogorov_sf", "psi", "chi2_sf", "chi2_test", "js_distance", "DriftDetector",
           "DriftReport"]


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def kolmogorov_sf(x: float) -> float:
    """``P(K > x)`` for the Kolmogorov distribution."""
    if x <= 0:
        return 1.0
    if x < 1.18:  # small x: series for the CDF converges fast
        y = math.exp(-(math.pi ** 2) / (8 * x * x))
        cdf = math.sqrt(2 * math.pi) / x * sum(y ** ((2 * k - 1) ** 2) for k in range(1, 8))
        return min(1.0, max(0.0, 1.0 - cdf))
    s = 0.0
    for k in range(1, 101):
        term = (-1) ** (k - 1) * math.exp(-2 * k * k * x * x)
        s += term
        if abs(term) < 1e-16:
            break
    return min(1.0, max(0.0, 2 * s))


def ks_2samp(a: Any, b: Any) -> tuple[float, float]:
    """Two-sided two-sample KS test: ``(statistic, p_value)``."""
    a = np.sort(np.asarray(a, dtype=np.float64).ravel())
    b = np.sort(np.asarray(b, dtype=np.float64).ravel())
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("both samples must contain finite values")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / n
    cdf_b = np.searchsorted(b, grid, side="right") / m
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = math.sqrt(n * m / (n + m))
    return d, kolmogorov_sf((en + 0.12 + 0.11 / en) * d)


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        return bool(v != v)  # NaN, NaT
    except (TypeError, ValueError):  # pandas.NA: comparing it gives NA, which has no truth value
        return True


def _category_counts(reference: Any, current: Any) -> np.ndarray:
    """Rows per category as a ``(2, k)`` table (the reference, then the current sample).

    All missing values (None, NaN) are one category. Labels that cannot be sorted, such as text next to None in
    an object column, are fine.
    """
    ref, cur = np.asarray(reference).ravel(), np.asarray(current).ravel()
    both = np.concatenate([ref, cur])
    if both.dtype == object:
        index: dict = {}
        codes = np.array([index.setdefault(None if _is_missing(v) else v, len(index)) for v in both.tolist()],
                         dtype=np.intp)
        k = len(index)
    else:
        cats, codes = np.unique(both, return_inverse=True)
        codes, k = codes.ravel(), len(cats)  # NumPy 2.0.x returns the inverse in the input's shape
    return np.stack([np.bincount(codes[:len(ref)], minlength=k), np.bincount(codes[len(ref):], minlength=k)])


def _shares(counts: np.ndarray) -> np.ndarray:
    return counts / np.maximum(counts.sum(axis=-1, keepdims=True), 1)


def _number_counts(reference: Any, current: Any, bins: int) -> np.ndarray:
    """Like :func:`_category_counts` for numbers: rows between the quantiles of the reference, then non-finite rows."""
    ref, cur = _numbers(reference), _numbers(current)
    finite = ref[np.isfinite(ref)]
    # Only the inner quantiles are cuts. Where many rows share the lowest or highest value (a 0/1 column), that
    # value is a cut too, and so keeps a bin of its own.
    cuts = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1])) if finite.size else np.zeros(0)
    edges = np.concatenate([[-np.inf], cuts, [np.inf]])

    def count(x: np.ndarray) -> np.ndarray:
        x_finite = x[np.isfinite(x)]
        return np.append(np.histogram(x_finite, edges)[0], len(x) - len(x_finite))

    return np.stack([count(ref), count(cur)])


def _psi_of(counts: np.ndarray, eps: float = 1e-4) -> float:
    p, q = np.maximum(_shares(counts), eps)
    return float(np.sum((q - p) * np.log(q / p)))


def psi(reference: Any, current: Any, bins: int = 10, categorical: bool = False, eps: float = 1e-4) -> float:
    """Population stability index ``sum((p_cur - p_ref) * ln(p_cur / p_ref))``.

    Numbers are counted between the quantiles of the reference, and non-finite values in a class of their own.
    """
    return _psi_of(_category_counts(reference, current) if categorical
                   else _number_counts(reference, current, bins), eps)


def _gammainc_upper(a: float, x: float) -> float:
    """Regularised upper incomplete gamma ``Q(a, x)`` (series / continued fraction)."""
    if x <= 0:
        return 1.0
    lg = math.lgamma(a)
    if x < a + 1:  # series for P
        term = total = 1.0 / a
        ap = a
        for _ in range(1000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-x + a * math.log(x) - lg))
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)  # Lentz continued fraction for Q
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return min(1.0, math.exp(-x + a * math.log(x) - lg) * h)


def chi2_sf(x: float, df: int) -> float:
    """Survival function of the chi-square distribution."""
    if df < 1:
        raise ValueError("df must be >= 1")
    return _gammainc_upper(df / 2.0, x / 2.0)


def _chi2_of(counts: np.ndarray) -> tuple[float, float]:
    table = counts[:, counts.any(axis=0)].astype(np.float64)
    if table.shape[1] < 2 or not table.sum(axis=1).all():
        return 0.0, 1.0
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / table.sum()
    stat = float(np.sum((table - expected) ** 2 / expected))
    return stat, chi2_sf(stat, table.shape[1] - 1)


def chi2_test(reference: Any, current: Any) -> tuple[float, float]:
    """Chi-square test that ``reference`` and ``current`` share one category distribution.

    A test of homogeneity on the 2 x k table of category counts, with k - 1 degrees of freedom:
    the same as ``scipy.stats.chi2_contingency(table, correction=False)``. Both samples count as
    random, so a small reference sample does not inflate the false-alarm rate (testing against
    the reference *proportions* as if they were exact does). Returns ``(statistic, p_value)``.
    """
    return _chi2_of(_category_counts(reference, current))


def js_distance(reference: Any, current: Any) -> float:
    """Jensen–Shannon distance (base 2, in [0, 1]) between category distributions."""
    p, q = _shares(_category_counts(reference, current))
    mix = 0.5 * (p + q)

    def kl(x: np.ndarray, y: np.ndarray) -> float:
        mask = x > 0
        return float(np.sum(x[mask] * np.log2(x[mask] / y[mask])))

    return float(math.sqrt(max(0.0, 0.5 * kl(p, mix) + 0.5 * kl(q, mix))))


# --------------------------------------------------------------------------- #
# detector
# --------------------------------------------------------------------------- #
def _numbers(values: Any) -> np.ndarray:
    """``values`` as float64; None and pandas.NA in an object column become NaN."""
    a = np.asarray(values).ravel()
    if a.dtype == object:
        a = np.array([np.nan if _is_missing(v) else v for v in a.tolist()], dtype=object)
    return a.astype(np.float64)


def _is_numeric(a: np.ndarray) -> bool:
    """Whether a column holds measurements: floats, or an object column of real numbers and missing values."""
    if a.dtype != object:
        return a.dtype.kind == "f"
    present = [v for v in a.tolist() if not _is_missing(v)]
    return bool(present) and all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in present)


def _columns(data: Any, names: Optional[Sequence[str]] = None) -> dict[str, np.ndarray]:
    if isinstance(data, dict):
        return {str(k): np.asarray(v).ravel() if np.asarray(v).ndim <= 1 else np.asarray(v) for k, v in data.items()}
    arr = np.asarray(data)
    if arr.ndim == 1:
        return {(names or ["x"])[0]: arr}
    if arr.ndim != 2:
        raise ValueError("drift data must be 1-D, 2-D (samples x features) or a dict of columns")
    names = list(names) if names is not None else [f"f{i}" for i in range(arr.shape[1])]
    if len(names) != arr.shape[1]:
        raise ValueError("feature_names must have one name per column")
    return {n: arr[:, i] for i, n in enumerate(names)}


class DriftReport:
    """Per-feature results of :meth:`DriftDetector.detect`."""

    def __init__(self, features: dict[str, dict], share_threshold: float, n_reference: int, n_current: int) -> None:
        self.features = features
        self.drifted = [k for k, v in features.items() if v["drift"]]
        self.share = len(self.drifted) / max(len(features), 1)
        self.dataset_drift = self.share >= share_threshold and bool(self.drifted)
        self.n_reference, self.n_current = n_reference, n_current

    def to_dict(self) -> dict:
        return {"dataset_drift": self.dataset_drift, "drifted_features": self.drifted,
                "share_drifted": round(self.share, 4), "n_reference": self.n_reference,
                "n_current": self.n_current, "features": self.features}

    def to_markdown(self) -> str:
        lines = [f"**Dataset drift: {'yes' if self.dataset_drift else 'no'}** "
                 f"({len(self.drifted)}/{len(self.features)} features drifted; "
                 f"reference n={self.n_reference}, current n={self.n_current})", "",
                 "| feature | type | test | statistic | p-value | PSI | drift |", "|---|---|---|---|---|---|---|"]
        for name, f in self.features.items():
            lines.append(f"| {name} | {f['type']} | {f['test']} | {f['statistic']:.4f} | {f['p_value']:.3g} | "
                         f"{f['psi']:.4f} | {'**yes**' if f['drift'] else 'no'} |")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"DriftReport(dataset_drift={self.dataset_drift}, drifted={self.drifted})"


class DriftDetector:
    """Compare live data with a reference sample, feature by feature (see module docstring).

    Args:
        reference: ``(n, d)`` array, 1-D array or ``{feature: values}``.
        feature_names: names for the columns of a 2-D array.
        categorical: feature names to treat as categories (default: non-float columns
            and integer columns with at most ``max_categories`` distinct values).
        p_threshold, psi_threshold: drift thresholds (see module docstring).
        correction: ``"bonferroni"`` (divide ``p_threshold`` by the number of features) or ``None``.
        share_threshold: fraction of drifted features that flags dataset drift.
    """

    def __init__(self, reference: Any, feature_names: Optional[Sequence[str]] = None,
                 categorical: Optional[Sequence[str]] = None, p_threshold: float = 0.05, psi_threshold: float = 0.2,
                 correction: Optional[str] = "bonferroni", share_threshold: float = 0.5, max_categories: int = 20,
                 bins: int = 10) -> None:
        self.feature_names = feature_names
        self.reference = _columns(reference, feature_names)
        if not self.reference:
            raise ValueError("reference data has no features")
        self.n_reference = len(next(iter(self.reference.values())))
        if self.n_reference < 2:
            raise ValueError("the reference sample needs at least 2 rows")
        self.categorical = set(categorical) if categorical is not None else {
            k for k, v in self.reference.items()
            if not _is_numeric(v) and (v.dtype.kind not in "iu" or len(np.unique(v)) <= max_categories)}
        if correction not in (None, "bonferroni"):
            raise ValueError("correction must be 'bonferroni' or None")
        self.p_threshold, self.psi_threshold, self.correction = p_threshold, psi_threshold, correction
        self.share_threshold, self.bins = share_threshold, bins

    def detect(self, current: Any) -> DriftReport:
        cur = _columns(current, self.feature_names)
        missing = set(self.reference) - set(cur)
        if missing:
            raise ValueError(f"current data lacks features {sorted(missing)}")
        alpha = self.p_threshold / (len(self.reference) if self.correction == "bonferroni" else 1)
        out = {}
        n_cur = 0
        for name, ref in self.reference.items():
            values = cur[name]
            n_cur = len(values)
            if n_cur == 0:
                raise ValueError(f"current data has no rows for feature {name!r}")
            if name in self.categorical:
                counts = _category_counts(ref, values)
                stat, p = _chi2_of(counts)
                score = _psi_of(counts)
                entry = {"type": "categorical", "test": "chi2", "statistic": stat, "p_value": p, "psi": score,
                         "js_distance": js_distance(ref, values)}
            else:
                a, b = _numbers(ref), _numbers(values)
                fa, fb = a[np.isfinite(a)], b[np.isfinite(b)]
                if len(fa) and len(fb):
                    stat, p = ks_2samp(fa, fb)
                else:  # no values on at least one side: equal only if both are missing entirely
                    stat, p = (1.0, 0.0) if len(fa) or len(fb) else (0.0, 1.0)
                counts = _number_counts(a, b, self.bins)
                score = _psi_of(counts)
                entry = {"type": "numerical", "test": "ks", "statistic": stat, "p_value": p, "psi": score,
                         "reference_mean": float(fa.mean()) if len(fa) else None,
                         "current_mean": float(fb.mean()) if len(fb) else None,
                         "reference_missing": 1 - len(fa) / len(a), "current_missing": 1 - len(fb) / len(b)}
            entry["drift"] = bool(p < alpha or (score > self.psi_threshold and _chi2_of(counts)[1] < alpha))
            out[name] = entry
        return DriftReport(out, self.share_threshold, self.n_reference, n_cur)
