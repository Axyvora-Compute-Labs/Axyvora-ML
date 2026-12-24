"""Model evaluation reports (classification and regression) as dicts, Markdown, HTML or JSON files."""

from __future__ import annotations

import html
import json
from typing import Any, Optional, Sequence

import numpy as np

from .. import metrics as M

__all__ = ["EvaluationReport", "evaluate_classification", "evaluate_regression", "expected_calibration_error"]


def expected_calibration_error(y_true: Any, probs: Any, bins: int = 10) -> float:
    """ECE: average |accuracy - confidence| over confidence bins, weighted by bin size."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true).astype(np.int64)
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


class EvaluationReport:
    def __init__(self, task: str, metrics: dict, details: dict, name: str = "model") -> None:
        self.task, self.metrics, self.details, self.name = task, metrics, details, name

    def to_dict(self) -> dict:
        return {"name": self.name, "task": self.task, "metrics": self.metrics, **self.details}

    def to_json(self, path: Optional[str] = None) -> str:
        text = json.dumps(self.to_dict(), indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return text

    def to_markdown(self) -> str:
        lines = [f"# Evaluation report: {self.name} ({self.task})", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {v:.4f} |" for k, v in self.metrics.items()]
        if self.task == "classification":
            names = self.details["class_names"]
            lines += ["", "## Per class", "", "| class | precision | recall | f1 | support |", "|---|---|---|---|---|"]
            for c in self.details["per_class"]:
                lines.append(f"| {c['class']} | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | "
                             f"{c['support']} |")
            cm = np.asarray(self.details["confusion_matrix"])
            lines += ["", "## Confusion matrix (rows: true, columns: predicted)", "",
                      "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
            for name, row in zip(names, cm):
                lines.append(f"| **{name}** | " + " | ".join(str(int(v)) for v in row) + " |")
        else:
            r = self.details["residuals"]
            lines += ["", "## Residuals", "", "| statistic | value |", "|---|---|"]
            lines += [f"| {k} | {v:.4f} |" for k, v in r.items()]
        return "\n".join(lines)

    def to_html(self, path: Optional[str] = None) -> str:
        def table(rows: list[list[Any]], header: list[str]) -> str:
            head = "".join(f"<th>{html.escape(str(h))}</th>" for h in header)
            body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
            return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

        parts = [f"<h1>Evaluation report: {html.escape(self.name)} ({self.task})</h1>",
                 table([[k, f"{v:.4f}"] for k, v in self.metrics.items()], ["metric", "value"])]
        if self.task == "classification":
            parts.append("<h2>Per class</h2>" + table(
                [[c["class"], f"{c['precision']:.4f}", f"{c['recall']:.4f}", f"{c['f1']:.4f}", c["support"]]
                 for c in self.details["per_class"]], ["class", "precision", "recall", "f1", "support"]))
            names = self.details["class_names"]
            cm = np.asarray(self.details["confusion_matrix"])
            parts.append("<h2>Confusion matrix</h2>" + table(
                [[n] + [int(v) for v in row] for n, row in zip(names, cm)], ["true \\ predicted"] + list(names)))
        else:
            parts.append("<h2>Residuals</h2>" + table([[k, f"{v:.4f}"] for k, v in
                                                       self.details["residuals"].items()], ["statistic", "value"]))
        doc = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Evaluation report</title><style>"
               "body{font-family:system-ui,sans-serif;margin:2rem}table{border-collapse:collapse;margin:1rem 0}"
               "td,th{border:1px solid #ccc;padding:.3rem .6rem;text-align:right}</style></head><body>"
               + "".join(parts) + "</body></html>")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(doc)
        return doc


def evaluate_classification(y_true: Any, y_pred_or_probs: Any, class_names: Optional[Sequence[str]] = None,
                            name: str = "model") -> EvaluationReport:
    """Accuracy, macro/weighted precision-recall-F1, per-class table, confusion matrix; with probabilities
    also log-loss, top-2 accuracy, expected calibration error and (binary) ROC-AUC.

    ``y_pred_or_probs``: labels ``(n,)``, probabilities or logits per class ``(n, classes)``, or those of class 1 for a
    binary task, ``(n,)`` or ``(n, 1)``."""
    y = M._class_ids(np.asarray(y_true).reshape(-1), "y_true")
    out = np.asarray(y_pred_or_probs)
    if out.dtype.kind == "f" and np.isnan(out).any():
        raise ValueError("the predictions contain NaN")
    if out.dtype.kind == "f" and (out.ndim == 1 or out.shape[1] == 1):
        out = out.reshape(-1).astype(np.float64)
        cut = M._score_cut(y, out)
        if cut is not None:  # not labels: the probability of class 1, or its logit
            p1 = out if cut else 1 / (1 + np.exp(-out))
            out = np.stack([1 - p1, p1], axis=1)
    probs = out if out.ndim == 2 else None
    pred = out.argmax(axis=1) if probs is not None else out.astype(np.int64)
    n_classes = int(max(y.max(), pred.max(), (probs.shape[1] - 1) if probs is not None else 0)) + 1
    if class_names is not None:
        if len(class_names) < n_classes:
            raise ValueError(f"{len(class_names)} class names for {n_classes} classes")
        n_classes = len(class_names)
    names = list(class_names) if class_names is not None else [str(i) for i in range(n_classes)]
    cm = M.confusion_matrix(y, pred, n_classes)
    tp = np.diag(cm).astype(np.float64)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(n_classes), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(n_classes), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n_classes), where=(prec + rec) > 0)
    support = cm.sum(1)
    w = support / max(support.sum(), 1)
    occurs = cm.sum(0) + support > 0  # as M.f1_score and scikit-learn: classes without any sample are not averaged
    metrics = {"accuracy": float((pred == y).mean()), "macro_precision": float(prec[occurs].mean()),
               "macro_recall": float(rec[occurs].mean()), "macro_f1": float(f1[occurs].mean()),
               "weighted_f1": float((f1 * w).sum())}
    if probs is not None:
        p = probs.astype(np.float64)
        if p.min() < 0 or not np.allclose(p.sum(1), 1, atol=1e-3):  # logits -> probabilities
            p = np.exp(p - p.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
        metrics["log_loss"] = float(M.log_loss(y, p))
        if n_classes > 2:
            metrics["top2_accuracy"] = float(M.top_k_accuracy(y, p, k=2))
        metrics["ece"] = expected_calibration_error(y, p)
        if n_classes == 2:
            metrics["roc_auc"] = float(M.roc_auc_score(y, p[:, 1]))
    per_class = [{"class": names[i], "precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                  "support": int(support[i])} for i in range(n_classes)]
    return EvaluationReport("classification", metrics, {"class_names": names, "per_class": per_class,
                                                        "confusion_matrix": cm.tolist(), "n": int(len(y))}, name)


def evaluate_regression(y_true: Any, y_pred: Any, name: str = "model") -> EvaluationReport:
    y, p = np.asarray(y_true, dtype=np.float64).ravel(), np.asarray(y_pred, dtype=np.float64).ravel()
    res = y - p
    metrics = {"mae": float(M.mean_absolute_error(y, p)), "rmse": float(M.root_mean_squared_error(y, p)),
               "r2": float(M.r2_score(y, p)), "explained_variance": float(M.explained_variance_score(y, p))}
    residuals = {"mean": float(res.mean()), "std": float(res.std()), "p05": float(np.percentile(res, 5)),
                 "p50": float(np.percentile(res, 50)), "p95": float(np.percentile(res, 95)),
                 "max_abs": float(np.abs(res).max())}
    return EvaluationReport("regression", metrics, {"residuals": residuals, "n": int(len(y))}, name)
