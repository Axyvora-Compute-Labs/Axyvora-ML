"""Evaluation metrics (NumPy based; accept tensors, arrays or lists).

Functions follow scikit-learn naming.  Streaming metric objects (``Mean``,
``Accuracy``) accumulate over batches and are used by :class:`axyvora.train.Trainer`.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ._tensor import Tensor

__all__ = [
    "accuracy", "top_k_accuracy", "confusion_matrix", "precision_recall_fscore", "precision_score",
    "recall_score", "f1_score", "roc_auc_score", "average_precision_score", "log_loss", "mean_squared_error",
    "root_mean_squared_error", "mean_absolute_error", "mean_absolute_percentage_error", "r2_score",
    "explained_variance_score", "perplexity", "classification_report", "silhouette_score", "Metric", "Mean",
    "Accuracy",
]


def _np(x: Any) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.numpy()
    return np.asarray(x)


def _labels(y_pred: Any) -> np.ndarray:
    p = _np(y_pred)
    if p.ndim >= 2 and p.dtype.kind == "f":
        return p.argmax(-1)
    if p.dtype.kind == "f":
        return (p >= 0.5).astype(np.int64)
    return p


def accuracy(y_true: Any, y_pred: Any) -> float:
    """Fraction of correct predictions; ``y_pred`` may be labels, probabilities or logits."""
    t = _np(y_true).reshape(-1)
    return float((_labels(y_pred).reshape(-1) == t).mean())


def top_k_accuracy(y_true: Any, scores: Any, k: int = 5) -> float:
    s = _np(scores)
    t = _np(y_true).reshape(-1)
    topk = np.argsort(-s, axis=-1)[:, :k]
    return float((topk == t[:, None]).any(axis=1).mean())


def confusion_matrix(y_true: Any, y_pred: Any, num_classes: Optional[int] = None) -> np.ndarray:
    t = _np(y_true).reshape(-1).astype(np.int64)
    p = _labels(y_pred).reshape(-1).astype(np.int64)
    n = num_classes or int(max(t.max(initial=0), p.max(initial=0)) + 1)
    return np.bincount(t * n + p, minlength=n * n).reshape(n, n)


def precision_recall_fscore(y_true: Any, y_pred: Any, average: Optional[str] = "macro", pos_label: int = 1,
                            num_classes: Optional[int] = None, beta: float = 1.0):
    """Precision, recall and F-beta. ``average`` in {"macro", "micro", "weighted", "binary", None}."""
    cm = confusion_matrix(y_true, y_pred, num_classes).astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    support = cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        b2 = beta * beta
        f = np.where(prec + rec > 0, (1 + b2) * prec * rec / (b2 * prec + rec), 0.0)
    if average == "binary":
        return float(prec[pos_label]), float(rec[pos_label]), float(f[pos_label])
    if average == "micro":
        p = tp.sum() / max(tp.sum() + fp.sum(), 1e-12)
        r = tp.sum() / max(tp.sum() + fn.sum(), 1e-12)
        fm = (1 + beta * beta) * p * r / max(beta * beta * p + r, 1e-12)
        return float(p), float(r), float(fm)
    if average == "macro":
        return float(prec.mean()), float(rec.mean()), float(f.mean())
    if average == "weighted":
        w = support / max(support.sum(), 1e-12)
        return float((prec * w).sum()), float((rec * w).sum()), float((f * w).sum())
    return prec, rec, f


def precision_score(y_true: Any, y_pred: Any, average: str = "macro", **kw: Any) -> float:
    return precision_recall_fscore(y_true, y_pred, average, **kw)[0]


def recall_score(y_true: Any, y_pred: Any, average: str = "macro", **kw: Any) -> float:
    return precision_recall_fscore(y_true, y_pred, average, **kw)[1]


def f1_score(y_true: Any, y_pred: Any, average: str = "macro", **kw: Any) -> float:
    return precision_recall_fscore(y_true, y_pred, average, **kw)[2]


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def roc_auc_score(y_true: Any, scores: Any) -> float:
    """Binary ROC AUC via the Mann-Whitney U statistic (ties get half credit)."""
    t = _np(y_true).reshape(-1).astype(bool)
    s = _np(scores)
    if s.ndim == 2:
        s = s[:, 1]
    s = s.reshape(-1)
    n_pos, n_neg = int(t.sum()), int((~t).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc_score needs both positive and negative samples")
    ranks = _rankdata(s)
    return float((ranks[t].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision_score(y_true: Any, scores: Any) -> float:
    t = _np(y_true).reshape(-1).astype(bool)
    s = _np(scores).reshape(-1)
    order = np.argsort(-s, kind="mergesort")
    tp = np.cumsum(t[order])
    precision = tp / np.arange(1, len(t) + 1)
    return float((precision * t[order]).sum() / max(t.sum(), 1))


def log_loss(y_true: Any, probs: Any, eps: float = 1e-15) -> float:
    t = _np(y_true).reshape(-1).astype(np.int64)
    p = np.clip(_np(probs), eps, 1 - eps)
    if p.ndim == 1:
        p = np.stack([1 - p, p], axis=1)
    return float(-np.log(p[np.arange(len(t)), t]).mean())


def mean_squared_error(y_true: Any, y_pred: Any) -> float:
    return float(((_np(y_true) - _np(y_pred)) ** 2).mean())


def root_mean_squared_error(y_true: Any, y_pred: Any) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: Any, y_pred: Any) -> float:
    return float(np.abs(_np(y_true) - _np(y_pred)).mean())


def mean_absolute_percentage_error(y_true: Any, y_pred: Any, eps: float = 1e-8) -> float:
    t = _np(y_true)
    return float((np.abs(t - _np(y_pred)) / np.maximum(np.abs(t), eps)).mean())


def r2_score(y_true: Any, y_pred: Any) -> float:
    t, p = _np(y_true).astype(np.float64), _np(y_pred).astype(np.float64)
    ss_res = ((t - p) ** 2).sum()
    ss_tot = ((t - t.mean(axis=0)) ** 2).sum()
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def explained_variance_score(y_true: Any, y_pred: Any) -> float:
    t, p = _np(y_true).astype(np.float64), _np(y_pred).astype(np.float64)
    return float(1.0 - np.var(t - p) / np.var(t)) if np.var(t) > 0 else 0.0


def perplexity(mean_nll: float) -> float:
    return float(np.exp(mean_nll))


def classification_report(y_true: Any, y_pred: Any, target_names: Optional[Sequence[str]] = None,
                          digits: int = 3) -> str:
    cm = confusion_matrix(y_true, y_pred, len(target_names) if target_names else None)
    prec, rec, f1 = precision_recall_fscore(y_true, y_pred, None, num_classes=cm.shape[0])
    support = cm.sum(1)
    names = list(target_names) if target_names else [str(i) for i in range(cm.shape[0])]
    width = max(12, max(len(n) for n in names))
    lines = [f"{'':>{width}} {'precision':>9} {'recall':>9} {'f1-score':>9} {'support':>9}"]
    for i, n in enumerate(names):
        lines.append(f"{n:>{width}} {prec[i]:>9.{digits}f} {rec[i]:>9.{digits}f} {f1[i]:>9.{digits}f} {support[i]:>9d}")
    acc = np.trace(cm) / max(cm.sum(), 1)
    lines.append("")
    lines.append(f"{'accuracy':>{width}} {'':>9} {'':>9} {acc:>9.{digits}f} {cm.sum():>9d}")
    lines.append(f"{'macro avg':>{width}} {prec.mean():>9.{digits}f} {rec.mean():>9.{digits}f} "
                 f"{f1.mean():>9.{digits}f} {cm.sum():>9d}")
    return "\n".join(lines)


def silhouette_score(x: Any, labels: Any) -> float:
    """Mean silhouette coefficient (O(n^2) memory; intended for <= ~10k points)."""
    a = _np(x).astype(np.float64)
    lab = _np(labels).reshape(-1)
    sq = (a * a).sum(1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * a @ a.T, 0.0))
    uniq = np.unique(lab)
    if len(uniq) < 2:
        raise ValueError("silhouette_score needs at least 2 clusters")
    intra = np.zeros(len(a))
    inter = np.full(len(a), np.inf)
    for c in uniq:
        m = lab == c
        cnt = m.sum()
        mean_d = d[:, m].sum(1) / np.maximum(cnt - m.astype(int), 1)
        intra[m] = mean_d[m]
        inter[~m] = np.minimum(inter[~m], d[~m][:, m].mean(1))
    s = (inter - intra) / np.maximum(np.maximum(intra, inter), 1e-12)
    return float(s.mean())


# --------------------------------------------------------------------------- #
# streaming metrics
# --------------------------------------------------------------------------- #
class Metric:
    name = "metric"

    def reset(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def update(self, *args: Any) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def compute(self) -> float:  # pragma: no cover - abstract
        raise NotImplementedError


class Mean(Metric):
    def __init__(self, name: str = "mean") -> None:
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.total, self.count = 0.0, 0

    def update(self, value: Any, n: int = 1) -> None:
        self.total += float(_np(value).mean()) * n
        self.count += n

    def compute(self) -> float:
        return self.total / max(self.count, 1)


class Accuracy(Metric):
    name = "accuracy"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.correct, self.count = 0, 0

    def update(self, y_pred: Any, y_true: Any) -> None:
        t = _np(y_true).reshape(-1)
        self.correct += int((_labels(y_pred).reshape(-1) == t).sum())
        self.count += len(t)

    def compute(self) -> float:
        return self.correct / max(self.count, 1)
