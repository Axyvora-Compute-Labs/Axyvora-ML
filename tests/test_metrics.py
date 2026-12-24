"""``ax.metrics`` against scikit-learn, and the inputs where a wrong number is easy to miss."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.metrics as M
from axyvora.tracking import evaluate_classification, evaluate_regression


def test_matches_scikit_learn_on_random_data():
    sk = pytest.importorskip("sklearn.metrics")
    r = np.random.default_rng(0)
    for _ in range(150):
        n, k = int(r.integers(1, 40)), int(r.integers(2, 6))
        y = r.integers(0, k, n)
        p = np.where(r.random(n) < 0.6, y, r.integers(0, k, n))
        dtype = r.choice([np.int64, np.int8, np.uint8, np.float32, np.float64])  # labels are often stored as floats
        a, b = y.astype(dtype), p.astype(dtype)
        assert M.accuracy(a, b) == pytest.approx(sk.accuracy_score(y, p))
        for average in ("macro", "micro", "weighted"):
            np.testing.assert_allclose(
                M.precision_recall_fscore(a, b, average, beta=0.5),
                sk.precision_recall_fscore_support(y, p, average=average, beta=0.5, zero_division=0)[:3])
        np.testing.assert_allclose(
            M.precision_recall_fscore(a, b, "macro", num_classes=k),
            sk.precision_recall_fscore_support(y, p, average="macro", labels=range(k), zero_division=0)[:3])
        np.testing.assert_array_equal(M.confusion_matrix(a, b, k), sk.confusion_matrix(y, p, labels=range(k)))
        probs = r.dirichlet(np.ones(k), n)
        assert M.log_loss(y, probs) == pytest.approx(sk.log_loss(y, probs, labels=range(k)))
        target = (r.random(n) < 0.4).astype(int)
        scores = np.round(r.normal(size=n) + target, int(r.integers(0, 3)))  # with ties
        if 0 < target.sum() < n:
            assert M.roc_auc_score(target, scores) == pytest.approx(sk.roc_auc_score(target, scores))
            ap = sk.average_precision_score(target, scores)
            assert M.average_precision_score(target, scores) == pytest.approx(ap)
        t = r.normal(size=(n + 1, int(r.integers(1, 4)))) * 10.0 ** r.integers(-3, 4)
        q = t + r.normal(size=t.shape) * r.choice([0.0, 0.1, 1.0])
        for name in ("mean_squared_error", "mean_absolute_error", "mean_absolute_percentage_error", "r2_score",
                     "explained_variance_score"):
            assert getattr(M, name)(t, q) == pytest.approx(getattr(sk, name)(t, q), rel=1e-6), name
        x, clusters = r.normal(size=(n + 4, 3)), np.append(r.integers(0, 3, n + 2), [3, 0])  # 3: a cluster of one
        assert M.silhouette_score(x, clusters) == pytest.approx(sk.silhouette_score(x, clusters))


def test_a_column_and_a_vector_are_the_same_targets():
    """(n,) against (n, 1) used to broadcast to n x n: every target compared with every prediction."""
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.5, 2.0, 3.0, 4.0])
    for a, b in ((y, p[:, None]), (y[:, None], p), (ax.tensor(y), ax.tensor(p[:, None]))):
        assert M.mean_squared_error(a, b) == 0.0625 and M.mean_absolute_error(a, b) == 0.125
        assert M.root_mean_squared_error(a, b) == 0.25
        assert M.mean_absolute_percentage_error(a, b) == 0.125
        assert M.r2_score(a, b) == pytest.approx(0.95)
        assert M.explained_variance_score(a, b) == pytest.approx(1 - np.var(y - p) / np.var(y))
    for b in (np.zeros(3), np.zeros((4, 2)), np.zeros((3, 1)), np.zeros((2, 2))):
        with pytest.raises(ValueError, match=r"y_true has shape \(4,\)"):
            M.mean_squared_error(y, b)
    with pytest.raises(ValueError, match="shape"):  # one output predicted, three expected
        M.mean_squared_error(np.zeros((4, 3)), np.zeros((4, 1)))
    table = np.arange(8.0).reshape(4, 2)  # constant predictions as a baseline
    for baseline in (table.mean(0), table.mean(0, keepdims=True)):
        assert M.mean_squared_error(table, baseline) == 5.0
    assert M.mean_squared_error(y, 2.5) == 1.25 and M.r2_score(y, y.mean()) == 0.0


def test_small_integer_and_half_precision_values_do_not_overflow():
    a, b = np.array([3, 250], dtype=np.uint8), np.array([5, 10], dtype=np.uint8)
    assert M.mean_squared_error(a, b) == (4 + 240 ** 2) / 2 and M.mean_absolute_error(a, b) == 121.0
    assert M.mean_squared_error(np.float16([300.0]), np.float16([0.0])) == 90000.0
    assert M.log_loss([1, 0], np.float32([1.0, 0.0])) == pytest.approx(0, abs=1e-12)
    assert M.log_loss([0], np.float32([1.0])) == pytest.approx(-np.log(1e-15), rel=1e-3)  # it was infinite


def test_one_score_per_sample():
    """Shape (n, 1), the output of a one-unit binary classifier, was read as class 0 for every sample."""
    y = np.array([0, 1, 1, 0])
    probs, logits = np.array([0.2, 0.9, 0.6, 0.4]), np.array([-1.5, 3.0, 0.3, -0.2])
    for scores in (probs, probs[:, None], logits, logits[:, None], ax.tensor(logits[:, None])):
        assert M.accuracy(y, scores) == 1.0 and M.f1_score(y, scores, "binary") == 1.0
    acc = M.Accuracy()
    acc.update(ax.tensor(logits[:, None]), ax.tensor(y))
    assert acc.compute() == 1.0
    assert M.accuracy(y, np.array([-2.0, 3.0, 1.0, -1.0])) == 1.0  # whole numbers, but no class is negative
    assert M.accuracy(np.array([-1, 1]), np.array([-1.0, 1.0])) == 1.0  # unless these are the labels
    assert M.accuracy([1.0, 2.0, 3.0], [1.0, 2.0, 2.0]) == pytest.approx(2 / 3)  # float labels are not probabilities
    with pytest.raises(ValueError, match=r"scores of shape \(n, classes\)"):
        M.accuracy([0, 1, 2], [0.1, 0.8, 1.7])
    rep = evaluate_classification(y, logits)
    assert rep.metrics["accuracy"] == rep.metrics["roc_auc"] == 1.0
    p = 1 / (1 + np.exp(-logits))
    assert rep.metrics["log_loss"] == pytest.approx(-np.log(np.where(y == 1, p, 1 - p)).mean())
    assert evaluate_classification(y, probs[:, None]).metrics["log_loss"] == pytest.approx(M.log_loss(y, probs))


def test_nan_predictions_are_not_class_zero():
    """argmax of a NaN row is 0, so a diverged model scored the share of class 0, often a high accuracy."""
    y = np.array([0, 0, 0, 1])
    broken = np.full((4, 2), np.nan)
    assert M.accuracy(y, broken) == 0.0 and M.accuracy(y, np.full(4, np.nan)) == 0.0
    assert M.precision_recall_fscore(y, broken) == (0.0, 0.0, 0.0)
    partly = np.array([[0.9, 0.1], [np.nan, 0.2], [0.8, 0.2], [0.1, 0.9]])
    assert M.accuracy(y, partly) == 0.75
    assert M.precision_recall_fscore(y, partly, None)[1].tolist() == [pytest.approx(2 / 3), 1.0]
    assert M.top_k_accuracy(y, broken, k=2) == 0.0
    for f in (M.confusion_matrix, M.roc_auc_score, M.average_precision_score, evaluate_classification):
        with pytest.raises(ValueError, match="NaN"):
            f(y, broken if f is not M.average_precision_score else broken[:, 0])
    assert np.isnan(M.r2_score([1.0, 2.0], [np.nan, 1.0])) and np.isnan(M.mean_squared_error([1.0], [np.nan]))


def test_ties_do_not_depend_on_the_order_of_the_samples():
    y = np.array([1, 1, 0, 0, 0, 0])
    constant = np.full(6, 0.5)
    for order in (y, y[::-1]):  # it was 1.0 for the first order
        assert M.average_precision_score(order, constant) == pytest.approx(1 / 3)
    assert M.average_precision_score([0, 0], [0.1, 0.2]) == 0.0


def test_binary_labels_are_checked():
    s = [0.1, 0.2, 0.9]
    assert M.roc_auc_score([-1, -1, 1], s) == M.average_precision_score([-1, -1, 1], s) == 1.0
    for f in (M.roc_auc_score, M.average_precision_score):
        for y in ([0, 1, 2], [1, 1, 2]):  # both were turned into "everything but 0 is positive"
            with pytest.raises(ValueError, match="positive_label"):
                f(y, s)
        with pytest.raises(ValueError, match="one score per sample"):
            f([0, 1, 1], np.zeros((3, 3)))
        with pytest.raises(ValueError, match="one score per sample"):
            f([0, 1], s)


def test_classes_that_never_occur_and_labels_out_of_range():
    assert M.f1_score([1, 2, 1], [1, 2, 1]) == 1.0  # it was 0.667: class 0 does not exist here
    assert M.f1_score([1, 2, 1], [1, 2, 1], num_classes=4) == 0.5
    assert M.precision_recall_fscore([0, 0], [0, 0], "binary") == (0.0, 0.0, 0.0)
    report = M.classification_report([1, 2, 1], [1, 2, 1])
    assert [line.split()[0] for line in report.splitlines()[1:3]] == ["1", "2"]
    assert report.splitlines()[-1].split()[2:5] == ["1.000"] * 3
    rep = evaluate_classification([1, 2, 1], [1, 2, 1])
    assert rep.metrics["macro_f1"] == 1.0
    with pytest.raises(ValueError, match="2 class names for 3 classes"):
        evaluate_classification([1, 2, 1], [1, 2, 1], class_names=["a", "b"])
    assert evaluate_classification([0, 1], [0, 1], class_names=["a", "b", "c"]).details["per_class"][2]["support"] == 0
    with pytest.raises(ValueError, match="only 3 classes"):  # 3 spilled into the next row of the matrix
        M.confusion_matrix([0, 1, 1], [0, 3, 1], num_classes=3)
    for y, p in (([1, -1], [1, 1]), ([1, 1], [1, -1]), (["a", "b"], ["a", "b"]), ([0.5, 1], [0, 1])):
        with pytest.raises(ValueError, match="class numbers"):
            M.confusion_matrix(y, p)
    assert M.accuracy(["a", "b"], ["a", "c"]) == 0.5
    with pytest.raises(ValueError, match="class numbers"):  # -1 picked the last class
        M.log_loss([0, -1], [[0.5, 0.5], [0.9, 0.1]])
    with pytest.raises(ValueError, match="only 2 classes"):
        M.log_loss([0, 2], [[0.5, 0.5], [0.9, 0.1]])
    with pytest.raises(ValueError, match="softmax"):
        M.log_loss([0, 1], [[2.0, -1.0], [0.1, 3.0]])
    with pytest.raises(ValueError, match="average"):
        M.f1_score([0, 1], [0, 1], average="Macro")


@pytest.mark.parametrize("y, p", [([0, 1, 1], [0]), ([0], [0, 1, 1]), ([0, 1, 1], np.zeros((2, 2)))])
def test_lengths_have_to_match(y, p):
    acc = M.Accuracy()
    for f in (M.accuracy, M.confusion_matrix, M.f1_score, lambda a, b: acc.update(b, a)):
        with pytest.raises(ValueError, match="y_true has"):
            f(y, p)
    with pytest.raises(ValueError):
        M.top_k_accuracy(y, p, k=1)


def test_constant_targets_and_outputs_of_different_scale():
    constant = np.full(10, 0.1)  # its mean is not 0.1 in floating point: the R2 was -5e32
    assert M.r2_score(constant, constant) == M.explained_variance_score(constant, constant) == 1.0
    assert M.r2_score(constant, constant + 1) == 0.0 and M.explained_variance_score(constant, np.arange(10.0)) == 0.0
    r = np.random.default_rng(1)
    t = r.normal(size=(50, 2)) * [1e4, 1.0]
    p = np.stack([t[:, 0], r.normal(size=50)], axis=1)  # the small output is not predicted at all
    assert M.r2_score(t, p) < 0.6  # it was 0.99999999: only the large output counted
    offset = t + [0.0, 5.0]
    assert M.explained_variance_score(t, offset) == pytest.approx(1.0)
    assert evaluate_regression(t[:, 1], t[:, 1:]).metrics["r2"] == 1.0
