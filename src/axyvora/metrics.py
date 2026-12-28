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
    "recall_score", "f1_score", "roc_auc_score", "average_precision_score", "log_loss", "brier_score",
    "calibration_error", "mean_squared_error", "root_mean_squared_error", "mean_absolute_error",
    "mean_absolute_percentage_error", "r2_score", "explained_variance_score", "perplexity",
    "classification_report", "silhouette_score", "Metric", "Mean", "Accuracy",
]


def _np(x: Any) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.numpy()
    return np.asarray(x)


def _score_cut(t: np.ndarray, p: np.ndarray) -> Optional[float]:
    """How to read one float per sample: ``None`` if they are labels, else the score at which class 1 begins.

    Whole numbers are labels (an estimator trained on float labels returns 1.0, 2.0, ...), unless some are negative
    and the true labels are not. Other values are probabilities of class 1 if all are in [0, 1], and logits if not.
    """
    finite = p[np.isfinite(p)]
    if finite.size and (finite == np.floor(finite)).all() and (finite.min() >= 0 or (t.dtype.kind in "if"
                                                                                     and t.min(initial=0) < 0)):
        return None
    if not np.isin(t, (0, 1)).all():
        raise ValueError("y_pred holds one score per sample, which needs the true labels 0 and 1; for more classes "
                         "pass predicted labels, or scores of shape (n, classes)")
    return 0.5 if finite.size and finite.min() >= 0 and finite.max() <= 1 else 0.0


def _label_pairs(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """True labels, predicted labels and a mask of NaN predictions, which match no label; one entry per sample."""
    t, p = _np(y_true).reshape(-1), _np(y_pred)
    shape, nan = p.shape, np.zeros(1, dtype=bool)
    if p.dtype.kind == "f" and p.ndim >= 2 and p.shape[-1] != 1:
        top = p.argmax(-1)
        nan = np.isnan(np.take_along_axis(p, top[..., None], -1))  # argmax stops at the first NaN of a row
        p = top
    p, nan = p.reshape(-1), nan.reshape(-1)
    if len(p) != len(t):
        raise ValueError(f"y_true has {len(t)} labels, but y_pred of shape {shape} holds {len(p)} predictions")
    if p.dtype.kind == "f":
        nan, cut = np.isnan(p), _score_cut(t, p)
        p = np.where(nan, 0, p) if cut is None else (p >= cut).astype(np.int64)
    return t, p, np.broadcast_to(nan, p.shape)


def _class_ids(a: np.ndarray, name: str, n: Optional[int] = None) -> np.ndarray:
    """``a`` as int64, checked to hold class numbers (below ``n`` if given)."""
    if a.dtype.kind not in "biuf" or (a.dtype.kind == "f" and not (a == np.floor(a)).all()) or a.min(initial=0) < 0:
        raise ValueError(f"{name} must hold class numbers 0, 1, 2, ...; encode other labels first, "
                         "for example with ax.ml.LabelEncoder")
    if n is not None and a.max(initial=0) >= n:
        raise ValueError(f"{name} has the label {int(a.max())}, but there are only {n} classes (0 to {n - 1})")
    return a.astype(np.int64)


def _confusion(y_true: Any, y_pred: Any, num_classes: Optional[int]) -> tuple[np.ndarray, np.ndarray]:
    """The confusion matrix, and per true class the samples whose prediction is NaN."""
    t, p, nan = _label_pairs(y_true, y_pred)
    t, p = _class_ids(t, "y_true", num_classes), _class_ids(p, "y_pred", num_classes)
    n = num_classes or int(max(t.max(initial=0), p.max(initial=0)) + 1)
    return (np.bincount(t[~nan] * n + p[~nan], minlength=n * n).reshape(n, n), np.bincount(t[nan], minlength=n))


def accuracy(y_true: Any, y_pred: Any) -> float:
    """Fraction of correct predictions; ``y_pred`` may be labels, probabilities or logits.

    Shapes: labels like ``y_true``; one score per sample, ``(n,)`` or ``(n, 1)``, for the classes 0 and 1; or one per
    class, ``(n, classes)``. A NaN prediction counts as wrong.
    """
    t, p, nan = _label_pairs(y_true, y_pred)
    return float(((p == t) & ~nan).mean())


def top_k_accuracy(y_true: Any, scores: Any, k: int = 5) -> float:
    s = _np(scores)
    t = _np(y_true).reshape(-1)
    if s.ndim != 2 or len(s) != len(t):
        raise ValueError(f"top_k_accuracy needs scores of shape ({len(t)}, classes), got {s.shape}")
    topk = np.argsort(-s.astype(np.float64), axis=-1, kind="stable")[:, :k]
    hit = topk == t[:, None]
    return float((hit & ~np.isnan(np.take_along_axis(s, topk, 1))).any(axis=1).mean())


def confusion_matrix(y_true: Any, y_pred: Any, num_classes: Optional[int] = None) -> np.ndarray:
    """Counts per (true class, predicted class); ``y_pred`` as in :func:`accuracy`."""
    cm, nan = _confusion(y_true, y_pred, num_classes)
    if nan.any():
        raise ValueError(f"y_pred is NaN for {int(nan.sum())} samples: they have no predicted class")
    return cm


def precision_recall_fscore(y_true: Any, y_pred: Any, average: Optional[str] = "macro", pos_label: int = 1,
                            num_classes: Optional[int] = None, beta: float = 1.0):
    """Precision, recall and F-beta. ``average`` in {"macro", "micro", "weighted", "binary", None}.

    ``None`` returns one value per class ``0 .. K - 1``. As in scikit-learn, ``"macro"`` averages over the classes that
    occur in ``y_true`` or ``y_pred``; with ``num_classes`` it averages over all of them, and a class without
    samples counts as 0. Samples with a NaN prediction count as missed.
    """
    if average not in ("macro", "micro", "weighted", "binary", None):
        raise ValueError(f"average must be 'macro', 'micro', 'weighted', 'binary' or None, got {average!r}")
    counts, missed = _confusion(y_true, y_pred, num_classes)
    cm = counts.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    support = cm.sum(1) + missed
    fn = support - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        b2 = beta * beta
        f = np.where(prec + rec > 0, (1 + b2) * prec * rec / (b2 * prec + rec), 0.0)
    if average == "binary":
        if not 0 <= pos_label < len(tp):  # it never occurs: nothing to find and nothing found
            return 0.0, 0.0, 0.0
        return float(prec[pos_label]), float(rec[pos_label]), float(f[pos_label])
    if average == "micro":
        p = tp.sum() / max(tp.sum() + fp.sum(), 1e-12)
        r = tp.sum() / max(tp.sum() + fn.sum(), 1e-12)
        fm = (1 + beta * beta) * p * r / max(beta * beta * p + r, 1e-12)
        return float(p), float(r), float(fm)
    if average == "macro":
        shown = tp + fp + fn > 0 if num_classes is None else np.ones(len(tp), dtype=bool)
        if not shown.any():
            return 0.0, 0.0, 0.0
        return float(prec[shown].mean()), float(rec[shown].mean()), float(f[shown].mean())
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


def _binary_task(y_true: Any, scores: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(is positive, score)`` per sample. Labels are 0/1 or -1/1; scores ``(n,)``, ``(n, 1)`` or ``(n, 2)``."""
    t, s = _np(y_true).reshape(-1), _np(scores)
    if not (np.isin(t, (0, 1)).all() or np.isin(t, (-1, 1)).all()):
        raise ValueError(f"the true labels must be 0 and 1 (or -1 and 1), got {np.unique(t)[:5].tolist()}; for other "
                         "labels pass y_true == positive_label")
    if s.ndim == 2 and s.shape[1] == 2:
        s = s[:, 1]
    if s.size != len(t):
        raise ValueError(f"y_true has {len(t)} labels, but the scores have shape {s.shape}: one score per sample, or "
                         "one for each of two classes")
    s = s.reshape(-1)
    if np.isnan(s).any():
        raise ValueError("the scores contain NaN, which cannot be ranked")
    return t == 1, s


def roc_auc_score(y_true: Any, scores: Any) -> float:
    """Binary ROC AUC via the Mann-Whitney U statistic (ties get half credit)."""
    t, s = _binary_task(y_true, scores)
    n_pos, n_neg = int(t.sum()), int((~t).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc_score needs both positive and negative samples")
    ranks = _rankdata(s)
    return float((ranks[t].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision_score(y_true: Any, scores: Any) -> float:
    """Area under the precision-recall curve, ``sum((R_k - R_(k-1)) * P_k)`` over the distinct scores ``k``."""
    t, s = _binary_task(y_true, scores)
    order = np.argsort(-s.astype(np.float64), kind="stable")
    s, found = s[order], np.cumsum(t[order])
    # Samples with the same score are found together: only the last one of each group is a point of the curve.
    last = np.flatnonzero(np.append(s[1:] != s[:-1], True)) if len(s) else np.zeros(0, dtype=np.int64)
    tp = found[last]
    return float((np.diff(tp, prepend=0) * tp / (last + 1)).sum() / max(t.sum(), 1))


def log_loss(y_true: Any, probs: Any, eps: float = 1e-15) -> float:
    """Mean ``-log p(true class)``; ``probs`` is ``(n, classes)``, or ``(n,)`` / ``(n, 1)`` for P(class 1)."""
    p = _np(probs).astype(np.float64)  # 1 - eps is 1 in float32: a certain, wrong answer would cost infinity
    if p.size and (p.min() < -1e-6 or p.max() > 1 + 1e-6):
        raise ValueError(f"log_loss needs probabilities, got values from {p.min():.4g} to {p.max():.4g}; apply softmax "
                         "or sigmoid to logits first")
    p = np.clip(p, eps, 1 - eps)
    if p.ndim == 1 or p.shape[1] == 1:
        p = p.reshape(-1)
        p = np.stack([1 - p, p], axis=1)
    t = _class_ids(_np(y_true).reshape(-1), "y_true", p.shape[1])
    if len(t) != len(p):
        raise ValueError(f"y_true has {len(t)} labels, but there are probabilities for {len(p)} samples")
    return float(-np.log(p[np.arange(len(t)), t]).mean())


def _probabilities(y_true: Any, probs: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    p = _np(probs).astype(np.float64)
    if not p.size or not (p.min() >= -1e-6 and p.max() <= 1 + 1e-6):
        raise ValueError(f"{name} needs probabilities between 0 and 1, and at least one row")
    if p.ndim == 1 or p.shape[1] == 1:
        p = np.stack([1 - p.reshape(-1), p.reshape(-1)], axis=1)
    t = _class_ids(_np(y_true).reshape(-1), "y_true", p.shape[1])
    if len(t) != len(p):
        raise ValueError(f"y_true has {len(t)} labels, but there are probabilities for {len(p)} samples")
    return t, p


def brier_score(y_true: Any, probs: Any) -> float:
    """Mean squared error of probabilities, 0 is best; ``probs`` as in :func:`log_loss`.

    For P(class 1) or two classes it runs to 1 (the usual binary score), for more classes it sums over the classes
    and runs to 2.
    """
    t, p = _probabilities(y_true, probs, "brier_score")
    if p.shape[1] == 2:
        return float(((p[:, 1] - t) ** 2).mean())
    return float(((p - (t[:, None] == np.arange(p.shape[1]))) ** 2).sum(axis=1).mean())


def calibration_error(y_true: Any, probs: Any, n_bins: int = 10) -> float:
    """Expected calibration error: how far the confidence of the predicted class is from its accuracy.

    The rows are split into ``n_bins`` equal ranges of confidence, and the gaps averaged by their number of rows. 0.05
    means that confidence and accuracy differ by 5 points. Small samples give values above 0 even for perfect
    probabilities; ``probs`` as in :func:`log_loss`.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be at least 1, got {n_bins}")
    t, p = _probabilities(y_true, probs, "calibration_error")
    confidence, hit = p.max(axis=1), p.argmax(axis=1) == t
    at = np.clip(np.ceil(confidence * n_bins).astype(int) - 1, 0, n_bins - 1)
    return float(np.abs(np.bincount(at, hit - confidence, n_bins)).sum() / len(t))


def _values(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Both as float64 arrays of one shape (integers would wrap, float16 overflow when squared).

    ``(n,)`` and ``(n, 1)`` are the same data; plain broadcasting would compare every target with every prediction.
    A constant prediction, or one row of them for all samples, is fine.
    """
    t, p = _np(y_true).astype(np.float64), _np(y_pred).astype(np.float64)
    if [d for d in t.shape if d != 1] == [d for d in p.shape if d != 1]:
        return (t, p.reshape(t.shape)) if t.ndim else (t.reshape(p.shape), p)
    if t.ndim == 0 or p.size == 1 or (p.ndim < t.ndim or p.shape[0] == 1) and p.shape[-1] == t.shape[-1]:
        t, p = np.broadcast_arrays(t, p)
        return t, p
    raise ValueError(f"y_true has shape {t.shape}, but y_pred has shape {p.shape}")


def mean_squared_error(y_true: Any, y_pred: Any) -> float:
    t, p = _values(y_true, y_pred)
    return float(((t - p) ** 2).mean())


def root_mean_squared_error(y_true: Any, y_pred: Any) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: Any, y_pred: Any) -> float:
    t, p = _values(y_true, y_pred)
    return float(np.abs(t - p).mean())


def mean_absolute_percentage_error(y_true: Any, y_pred: Any, eps: float = 1e-8) -> float:
    t, p = _values(y_true, y_pred)
    return float((np.abs(t - p) / np.maximum(np.abs(t), eps)).mean())


def _explained(residual: np.ndarray, total: np.ndarray, constant: np.ndarray) -> float:
    """``1 - residual / total`` per output, averaged. A constant target is explained (1) or not at all (0)."""
    score = np.where(residual == 0, 1.0, 0.0)
    ok = ~constant & (total > 0)
    score[ok] = 1.0 - residual[ok] / total[ok]
    score[np.isnan(residual) | np.isnan(total)] = np.nan
    return float(score.mean())


def _by_output(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, p = _values(y_true, y_pred)
    t, p = (a.reshape(len(a), -1) if a.ndim else a.reshape(1, 1) for a in (t, p))
    return t, p, (t == t[:1]).all(axis=0)


def r2_score(y_true: Any, y_pred: Any) -> float:
    """Coefficient of determination; for several outputs ``(n, d)`` the mean of theirs, as in scikit-learn."""
    t, p, constant = _by_output(y_true, y_pred)
    return _explained(((t - p) ** 2).sum(axis=0), ((t - t.mean(axis=0)) ** 2).sum(axis=0), constant)


def explained_variance_score(y_true: Any, y_pred: Any) -> float:
    """Like :func:`r2_score`, but a constant offset of the predictions is not counted as an error."""
    t, p, constant = _by_output(y_true, y_pred)
    return _explained(np.var(t - p, axis=0), np.var(t, axis=0), constant)


def perplexity(mean_nll: float) -> float:
    return float(np.exp(mean_nll))


def classification_report(y_true: Any, y_pred: Any, target_names: Optional[Sequence[str]] = None,
                          digits: int = 3) -> str:
    """A text table of precision, recall, F1 and support per class (without ``target_names``: per class that occurs)."""
    cm = confusion_matrix(y_true, y_pred, len(target_names) if target_names else None)
    prec, rec, f1 = precision_recall_fscore(y_true, y_pred, None, num_classes=cm.shape[0])
    support = cm.sum(1)
    names = list(target_names) if target_names else [str(i) for i in range(cm.shape[0])]
    shown = np.arange(len(names)) if target_names else np.flatnonzero(support + cm.sum(0))
    width = max(12, max(len(n) for n in names))
    lines = [f"{'':>{width}} {'precision':>9} {'recall':>9} {'f1-score':>9} {'support':>9}"]
    for i in shown:
        n = names[i]
        lines.append(f"{n:>{width}} {prec[i]:>9.{digits}f} {rec[i]:>9.{digits}f} {f1[i]:>9.{digits}f} {support[i]:>9d}")
    acc = np.trace(cm) / max(cm.sum(), 1)
    lines.append("")
    lines.append(f"{'accuracy':>{width}} {'':>9} {'':>9} {acc:>9.{digits}f} {cm.sum():>9d}")
    lines.append(f"{'macro avg':>{width}} {prec[shown].mean():>9.{digits}f} {rec[shown].mean():>9.{digits}f} "
                 f"{f1[shown].mean():>9.{digits}f} {cm.sum():>9d}")
    return "\n".join(lines)


def silhouette_score(x: Any, labels: Any) -> float:
    """Mean silhouette coefficient (O(n^2) memory; intended for <= ~10k points). A cluster of one point scores 0."""
    a = _np(x).astype(np.float64)
    a = a - a.mean(axis=0)  # the distances below lose digits far from the origin (timestamps, coordinates)
    lab = _np(labels).reshape(-1)
    if len(lab) != len(a):
        raise ValueError(f"{len(a)} points, but {len(lab)} labels")
    sq = (a * a).sum(1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * a @ a.T, 0.0))
    uniq = np.unique(lab)
    if len(uniq) < 2:
        raise ValueError("silhouette_score needs at least 2 clusters")
    intra = np.zeros(len(a))
    inter = np.full(len(a), np.inf)
    alone = np.zeros(len(a), dtype=bool)
    for c in uniq:
        m = lab == c
        cnt = m.sum()
        alone[m] = cnt == 1
        mean_d = d[:, m].sum(1) / np.maximum(cnt - m.astype(int), 1)
        intra[m] = mean_d[m]
        inter[~m] = np.minimum(inter[~m], d[~m][:, m].mean(1))
    s = (inter - intra) / np.maximum(np.maximum(intra, inter), 1e-12)
    s[alone] = 0.0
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
        t, p, nan = _label_pairs(y_true, y_pred)
        self.correct += int(((p == t) & ~nan).sum())
        self.count += len(t)

    def compute(self) -> float:
        return self.correct / max(self.count, 1)
