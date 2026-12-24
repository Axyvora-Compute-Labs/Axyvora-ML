"""Synthetic data: tabular synthesis, minority oversampling, and quality / privacy evaluation.

::

    from axyvora import synthetic as syn

    gen = syn.GaussianCopula().fit(table)                # dict of columns (numeric arrays or categorical lists)
    fake = gen.sample(10_000, seed=0)                    # same columns, same types
    syn.fidelity_report(table, fake)                     # per-column KS / TVD, correlation gap
    syn.tstr(table_train, fake, table_test, target="label", model_fn=...)   # train on synthetic, test on real
    syn.distance_to_closest_record(table, fake)          # privacy sanity check (copies of real rows?)
    X_res, y_res = syn.smote(X, y, k=5)                  # balance classes by interpolation

* :class:`GaussianCopula` (as in the Synthetic Data Vault, Patki et al. 2016): each numeric
  column is mapped to normal scores through its empirical CDF, each categorical column to the
  normal quantile of its category's cumulative frequency band; a correlation matrix captures the
  dependence; samples are drawn from the multivariate normal and mapped back (numeric columns via
  interpolated empirical quantiles, so values stay within the observed range).
* :func:`smote` (Chawla et al. 2002): new minority samples on segments between a sample and one
  of its ``k`` nearest minority neighbours.
* Evaluation: Kolmogorov-Smirnov statistic (numeric), total variation distance (categorical),
  mean absolute difference of correlation matrices, TSTR utility, and distance to the closest
  real record (DCR) compared with the real data's own nearest-neighbour distances.

The copula is *not* differentially private; for formal privacy guarantees train with
:mod:`axyvora.privacy` or use a DP synthesiser.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from .vectordb import FlatIndex

__all__ = ["GaussianCopula", "smote", "fidelity_report", "tstr", "distance_to_closest_record", "ks_statistic"]


def _ndtri(p: np.ndarray) -> np.ndarray:
    """Inverse standard normal CDF (Acklam's rational approximation, |error| < 1.2e-9 relative)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    out = np.empty_like(p)
    lo, hi = p < 0.02425, p > 1 - 0.02425
    mid = ~(lo | hi)
    q = p[mid] - 0.5
    r = q * q
    out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    for mask, sign in ((lo, 1.0), (hi, -1.0)):
        qq = np.sqrt(-2 * np.log(p[mask] if sign > 0 else 1 - p[mask]))
        out[mask] = sign * (((((c[0] * qq + c[1]) * qq + c[2]) * qq + c[3]) * qq + c[4]) * qq + c[5]) / \
            ((((d[0] * qq + d[1]) * qq + d[2]) * qq + d[3]) * qq + 1)
    return out


def _ncdf(z: np.ndarray) -> np.ndarray:
    from .ops.elementwise import erf_array

    return 0.5 * (1 + erf_array(np.asarray(z, dtype=np.float64) / np.sqrt(2)))


def _is_categorical(col: Any) -> bool:
    arr = np.asarray(col)
    return arr.dtype.kind in "OUSb"


def _comparable(col: np.ndarray) -> np.ndarray:
    """Objects (strings with ``None`` or NaN between them) by their text, because they cannot be sorted."""
    return col.astype(str) if col.dtype.kind == "O" else col


def _correlation(a: np.ndarray) -> np.ndarray:
    """Correlation matrix of the columns; 0 for a constant column, which has none."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(np.corrcoef(a, rowvar=False)) if a.shape[1] > 1 else np.ones((1, 1))


class GaussianCopula:
    def __init__(self, categorical: Optional[Sequence[str]] = None) -> None:
        self.categorical = set(categorical or [])
        self.columns: list[str] = []

    def fit(self, table: dict) -> "GaussianCopula":
        sizes = {name: len(table[name]) for name in table}
        if not sizes or min(sizes.values()) == 0:
            raise ValueError("fit needs a table with at least one column and one row")
        if len(set(sizes.values())) > 1:
            raise ValueError(f"the columns differ in length: {sizes}")
        self.columns = list(table)
        self.n = n = len(table[self.columns[0]])
        self.kinds, self.meta = {}, {}
        z = np.zeros((n, len(self.columns)))
        rng = np.random.default_rng(0)
        for j, name in enumerate(self.columns):
            col = np.asarray(table[name])
            if name in self.categorical or _is_categorical(col):
                keys = _comparable(col)
                cats, first, counts = np.unique(keys, return_index=True, return_counts=True)
                freq = counts / counts.sum()
                upper = np.cumsum(freq)
                lower = upper - freq
                code = np.searchsorted(cats, keys)
                u = lower[code] + rng.random(n) * freq[code]  # uniform within the category's band
                self.kinds[name] = "cat"
                self.meta[name] = (col[first], upper)  # the values themselves, so that None comes back as None
            else:
                v = col.astype(np.float64)
                srt = np.sort(v)
                ranks = np.searchsorted(srt, v, side="right")
                u = (ranks - 0.5) / n
                self.kinds[name] = "int" if col.dtype.kind in "iu" else "num"
                self.meta[name] = (srt, col.dtype)
            z[:, j] = _ndtri(u)
        corr = _correlation(z)
        np.fill_diagonal(corr, 1.0)
        w, v = np.linalg.eigh(corr)  # project to the nearest positive semi-definite matrix
        self.corr = (v * np.maximum(w, 1e-8)) @ v.T
        return self

    def sample(self, n: int, seed: Optional[int] = None) -> dict:
        if not self.columns:
            raise RuntimeError("call fit(table) before sample")
        rng = np.random.default_rng(seed)
        z = rng.multivariate_normal(np.zeros(len(self.columns)), self.corr, size=n, method="cholesky")
        u = _ncdf(z)
        out = {}
        for j, name in enumerate(self.columns):
            if self.kinds[name] == "cat":
                cats, upper = self.meta[name]
                out[name] = cats[np.minimum(np.searchsorted(upper, u[:, j]), len(cats) - 1)]
            else:
                srt, dtype = self.meta[name]
                vals = np.interp(u[:, j] * (len(srt) - 1), np.arange(len(srt)), srt)
                out[name] = np.round(vals).astype(dtype) if self.kinds[name] == "int" else vals.astype(dtype)
        return out


def smote(X: Any, y: Any, k: int = 5, target_counts: Optional[dict] = None, seed: int = 0) -> tuple:
    """Oversample minority classes up to the majority count (or ``target_counts``)."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if not np.isfinite(X).all():
        raise ValueError("smote cannot interpolate NaN or infinite features: fill them in first")
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    goal = target_counts or {c: counts.max() for c in classes}
    xs, ys = [X], [y]
    for c, cnt in zip(classes, counts):
        need = int(goal.get(c, cnt)) - cnt
        if need <= 0:
            continue
        pts = X[y == c]
        if len(pts) < 2:
            xs.append(np.repeat(pts, need, axis=0))
            ys.append(np.full(need, c))
            continue
        nn = _neighbours(pts, min(k, len(pts) - 1))
        base = rng.integers(0, len(pts), need)
        nbr = nn[base, rng.integers(0, nn.shape[1], need)]
        gap = rng.random((need, 1))
        xs.append(pts[base] + gap * (pts[nbr] - pts[base]))
        ys.append(np.full(need, c))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


def _neighbours(pts: np.ndarray, k: int) -> np.ndarray:
    """The ``k`` nearest other rows of every row (in blocks: all differences at once take gigabytes)."""
    index = FlatIndex(pts.shape[1], "l2")
    index.add(pts - pts.mean(0))
    found = index.search(index.vectors, k + 1)[0]
    itself = found == np.arange(len(pts))[:, None]
    itself[~itself.any(1), -1] = True  # more than k identical rows: any k of the others will do
    return found[~itself].reshape(len(pts), k)


def ks_statistic(a: Any, b: Any) -> float:
    a, b = np.sort(np.asarray(a, np.float64)), np.sort(np.asarray(b, np.float64))
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a) -
                               np.searchsorted(b, grid, side="right") / len(b))))


def _encode(table: dict, ref: dict) -> np.ndarray:
    cols = []
    for name in ref:
        col, known = np.asarray(table[name]), np.asarray(ref[name])
        if _is_categorical(known):
            cols.append(np.searchsorted(np.unique(_comparable(known)), _comparable(col)).astype(np.float64))
        else:
            cols.append(col.astype(np.float64))
    return np.stack(cols, axis=1)


def _fill(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """``a`` with its missing numbers replaced by the column means of ``ref``."""
    known = ~np.isnan(ref)
    mean = np.where(known, ref, 0).sum(0) / np.maximum(known.sum(0), 1)
    return np.where(np.isnan(a), mean, a)


def fidelity_report(real: dict, synthetic: dict) -> dict:
    """Per-column KS (numeric) / TVD (categorical), their means, and the correlation-matrix gap."""
    cols = {}
    for name in real:
        r, s = np.asarray(real[name]), np.asarray(synthetic[name])
        if _is_categorical(r):
            r, s = _comparable(r), _comparable(s)
            cats = np.union1d(np.unique(r), np.unique(s))
            pr = np.array([(r == c).mean() for c in cats])
            ps = np.array([(s == c).mean() for c in cats])
            cols[name] = {"tvd": float(0.5 * np.abs(pr - ps).sum())}
        else:
            cols[name] = {"ks": ks_statistic(r, s)}
    rr = _encode(real, real)
    ss = _fill(_encode(synthetic, real), rr)
    gap = float(np.abs(_correlation(_fill(rr, rr)) - _correlation(ss)).mean())
    ks = [v["ks"] for v in cols.values() if "ks" in v]
    tvd = [v["tvd"] for v in cols.values() if "tvd" in v]
    return {"columns": cols, "mean_ks": float(np.mean(ks)) if ks else None,
            "mean_tvd": float(np.mean(tvd)) if tvd else None, "correlation_gap": gap}


def tstr(real_train: dict, synthetic: dict, real_test: dict, target: str,
         model_fn: Callable[[], Any]) -> dict:
    """Train-on-synthetic-test-on-real vs train-on-real-test-on-real accuracy (``model_fn()``: sklearn-style)."""
    feats = [c for c in real_train if c != target]

    def xy(t: dict) -> tuple:
        return _encode({c: t[c] for c in feats}, {c: real_train[c] for c in feats}), np.asarray(t[target])

    xr, yr = xy(real_train)
    xs, ys = xy(synthetic)
    xt, yt = xy(real_test)
    m_real, m_syn = model_fn().fit(xr, yr), model_fn().fit(xs, ys)
    acc_r = float((np.asarray(m_real.predict(xt)) == yt).mean())
    acc_s = float((np.asarray(m_syn.predict(xt)) == yt).mean())
    return {"trtr_accuracy": acc_r, "tstr_accuracy": acc_s, "utility_ratio": acc_s / max(acc_r, 1e-12)}


def distance_to_closest_record(real: dict, synthetic: dict, max_rows: int = 2000, seed: int = 0) -> dict:
    """Median distance from synthetic rows to their closest real row, vs real rows' own nearest-neighbour
    distance (standardised features). A ratio far below 1 suggests memorised (copied) records.

    The distances use at most ``max_rows`` rows of each table. ``exact_copies`` counts all synthetic rows
    that are also in the real table. A missing number counts as the mean of its column.
    """
    rng = np.random.default_rng(seed)
    r, s = _encode(real, real) + 0.0, _encode(synthetic, real) + 0.0  # + 0.0: -0.0 and 0.0 are the same value
    if len(r) < 2 or not len(s):
        raise ValueError("the comparison needs at least two real rows and one synthetic row")
    known = {row.tobytes() for row in r}
    copies = sum(row.tobytes() in known for row in s)
    r, s = _fill(r, r), _fill(s, r)
    mu, sd = r.mean(0), r.std(0) + 1e-12
    r, s = (r - mu) / sd, (s - mu) / sd
    r = r[rng.choice(len(r), min(len(r), max_rows), replace=False)]
    s = s[rng.choice(len(s), min(len(s), max_rows), replace=False)]

    def nn_dist(a: np.ndarray, b: np.ndarray, same: bool) -> np.ndarray:
        d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
        if same:
            np.fill_diagonal(d, np.inf)
        return np.sqrt(((a - b[d.argmin(1)]) ** 2).sum(1))  # `d` itself is not exact for close rows

    syn_d, real_d = nn_dist(s, r, False), nn_dist(r, r, True)
    return {"synthetic_to_real_median": float(np.median(syn_d)), "real_to_real_median": float(np.median(real_d)),
            "ratio": float(np.median(syn_d) / max(np.median(real_d), 1e-12)),
            "exact_copies": copies}
