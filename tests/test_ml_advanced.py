"""Boosting, uncertainty, density models and mixed-type preprocessing, checked against scikit-learn where it exists."""

import pickle

import numpy as np
import pytest

from axyvora import metrics, ml


def _data(n=2000, classes=0, seed=0, missing=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    f = np.sin(2 * x[:, 0]) + x[:, 1] * x[:, 2] + 0.5 * x[:, 3]
    y = f + 0.2 * rng.normal(size=n)
    if classes:
        y = np.digitize(y, np.quantile(y, np.arange(1, classes) / classes))
    if missing:
        x[rng.random(x.shape) < missing] = np.nan
    return x, y


# -- boosting ------------------------------------------------------------------------------------------ #
@pytest.mark.parametrize("missing", [0.0, 0.2])
def test_boosting_grows_the_trees_of_scikit_learn(missing):
    sk = pytest.importorskip("sklearn.ensemble")
    x, y = _data(missing=missing)
    x = np.round(x, 1)  # below 255 distinct values both use the same bins (percentiles are computed differently)
    for loss in ("squared_error", "absolute_error"):
        ours = ml.HistGradientBoostingRegressor(loss=loss, max_iter=20).fit(x, y).predict(x)
        theirs = sk.HistGradientBoostingRegressor(loss=loss, max_iter=20, early_stopping=False).fit(x, y).predict(x)
        if missing and loss == "absolute_error":
            # scikit-learn's gain in the 8th tree does not follow from its own predictions there (ours does), so the
            # trees part from then on: compare the result
            assert np.abs(y - ours).mean() < 1.02 * np.abs(y - theirs).mean()
        else:
            np.testing.assert_allclose(ours, theirs, atol=1e-6)
    for classes in (2, 3):
        c = np.digitize(y, np.quantile(y, np.arange(1, classes) / classes))
        ours = ml.HistGradientBoostingClassifier(max_iter=10).fit(x, c).predict_proba(x)
        theirs = sk.HistGradientBoostingClassifier(max_iter=10, early_stopping=False).fit(x, c).predict_proba(x)
        np.testing.assert_allclose(ours, theirs, atol=1e-6)


def test_quantile_boosting_is_as_good_as_scikit_learn():
    sk = pytest.importorskip("sklearn.ensemble")
    x, y = _data(6000)
    for q in (0.1, 0.8):  # splits of equal gain are common here and may be resolved differently: compare the loss
        kw = {"loss": "quantile", "quantile": q, "max_iter": 50}
        loss = []
        for m in (ml.HistGradientBoostingRegressor(**kw), sk.HistGradientBoostingRegressor(early_stopping=False, **kw)):
            r = y[4000:] - m.fit(x[:4000], y[:4000]).predict(x[4000:])
            loss.append(np.maximum(q * r, (q - 1) * r).mean())
        assert loss[0] < 1.05 * loss[1] and abs((r <= 0).mean() - q) < 0.1


@pytest.mark.parametrize("classes", [2, 4])
def test_boosted_classification_matches_scikit_learn(classes):
    sk = pytest.importorskip("sklearn.ensemble")
    x, y = _data(3000, classes, missing=0.05)
    names = np.array(["a", "b", "c", "d"])[y]
    ours = ml.HistGradientBoostingClassifier(max_iter=30).fit(x[:2000], names[:2000])
    theirs = sk.HistGradientBoostingClassifier(max_iter=30, early_stopping=False).fit(x[:2000], names[:2000])
    p, q = ours.predict_proba(x[2000:]), theirs.predict_proba(x[2000:])
    np.testing.assert_allclose(p.sum(1), 1)
    assert metrics.log_loss(y[2000:], p) < metrics.log_loss(y[2000:], q) * 1.05
    assert ours.score(x[2000:], names[2000:]) > theirs.score(x[2000:], names[2000:]) - 0.02
    assert ours.predict(x[:3]).dtype.kind == "U"


def test_missing_values_go_to_the_side_that_helps():
    x = np.array([[0.0], [1.0], [np.nan]] * 50)
    y = np.array([0.0, 0.0, 5.0] * 50)
    m = ml.HistGradientBoostingRegressor(max_iter=60, min_samples_leaf=5, learning_rate=0.5).fit(x, y)
    np.testing.assert_allclose(m.predict([[0.5], [np.nan]]), [0, 5], atol=1e-6)


def test_a_weight_of_two_is_the_row_twice():
    x, y = _data(400)
    w = np.random.default_rng(1).integers(1, 3, len(x))
    kw = {"max_iter": 5, "min_samples_leaf": 1, "max_leaf_nodes": 4, "max_bins": 255}
    a = ml.HistGradientBoostingRegressor(**kw).fit(x, y, sample_weight=w)
    b = ml.HistGradientBoostingRegressor(**kw)
    b.fit(x, y, sample_weight=w * 7.0)
    np.testing.assert_allclose(a.predict(x), b.predict(x), rtol=1e-9)
    x, y = np.round(x), y  # few distinct values: the bins do not depend on repeated rows
    a = ml.HistGradientBoostingRegressor(**kw).fit(x, y, sample_weight=w)
    b = ml.HistGradientBoostingRegressor(**kw).fit(np.repeat(x, w, axis=0), np.repeat(y, w))
    np.testing.assert_allclose(a.predict(x), b.predict(x), rtol=1e-9)


def test_early_stopping_importances_limits_and_pickle():
    x, y = _data(1500)
    m = ml.HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.3, early_stopping=True, random_state=0)
    m.fit(x, y)
    assert m.n_iter_ < 300 and m.n_iter_ == int(np.argmin(m.validation_score_)) + 1
    assert m.feature_importances_.sum() == pytest.approx(1) and set(np.argsort(m.feature_importances_)[:2]) == {4, 5}
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(x), m.predict(x))
    small = ml.HistGradientBoostingRegressor(max_iter=3, max_leaf_nodes=5, max_depth=2).fit(x, y)
    for (tree,) in small.estimators_:
        assert (tree.feature < 0).sum() <= 4
    with pytest.raises(ValueError, match="features"):
        m.predict(x[:, :2])
    with pytest.raises(ValueError, match="infinity"):
        m.predict(np.full((1, 6), np.inf))
    with pytest.raises(ValueError, match="loss"):
        ml.HistGradientBoostingRegressor(loss="huber").fit(x, y)
    constant = ml.HistGradientBoostingRegressor(max_iter=2).fit(np.ones((30, 2)), np.full(30, 3.0))
    np.testing.assert_allclose(constant.predict(np.zeros((2, 2))), 3)


# -- conformal prediction ------------------------------------------------------------------------------ #
def test_intervals_cover_as_promised_and_follow_the_noise():
    rng = np.random.default_rng(0)

    def draw(n):
        x = rng.uniform(0, 4, (n, 1))
        return x, np.sin(x[:, 0]) + rng.normal(size=n) * (0.05 + 0.3 * x[:, 0])

    quantiles = tuple(ml.HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=40) for q in (0.05, 0.95))
    covered = {"one": [], "pair": []}
    for seed in range(20):  # coverage is a statement about the average over calibration sets
        x, y = draw(400)
        xt, yt = draw(1000)
        for name, est in (("one", ml.LinearRegression()), ("pair", quantiles)):
            m = ml.ConformalRegressor(est, alpha=0.1, random_state=seed).fit(x, y)
            band = m.predict_interval(xt)
            covered[name].append(((band[:, 0] <= yt) & (yt <= band[:, 1])).mean())
    for name, c in covered.items():
        assert 0.88 < np.mean(c) < 0.94, name
    width = np.ptp(m.predict_interval([[0.2], [3.8]]), axis=1)
    assert width[1] > 2 * width[0]
    assert np.isinf(m.predict_interval([[1.0]], alpha=0.001)).all()  # 100 calibration rows cannot promise 99.9%


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_class_sets_cover_as_promised(method):
    x, y = _data(6000, 4)
    est = ml.HistGradientBoostingClassifier(max_iter=15)
    m = ml.ConformalClassifier(est, alpha=0.1, method=method, random_state=0).fit(x[:3000], y[:3000])
    sets = m.predict_set(x[3000:])
    assert sets.shape == (3000, 4) and 0.87 < sets[np.arange(3000), y[3000:]].mean() < 0.96
    assert 1 <= sets.sum(1).mean() < 3 and (method == "lac" or sets.any(1).all())
    assert m.predict_set(x[3000:], alpha=0.01).sum() > sets.sum()
    with pytest.raises(ValueError, match="alpha"):
        m.predict_set(x, alpha=0)


# -- calibration and metrics --------------------------------------------------------------------------- #
def test_isotonic_regression_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.isotonic")
    rng = np.random.default_rng(0)
    x, w = rng.integers(0, 40, 200).astype(float), rng.uniform(0.1, 2, 200)
    for sign in (1, -1):
        y = sign * np.log1p(x) + rng.normal(size=200)
        ours = ml.IsotonicRegression(increasing=sign > 0).fit(x, y, w)
        theirs = sk.IsotonicRegression(increasing=sign > 0, out_of_bounds="clip").fit(x, y, w)
        at = np.linspace(-3, 45, 97)
        np.testing.assert_allclose(ours.predict(at), theirs.predict(at), atol=1e-10)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic", "temperature"])
@pytest.mark.parametrize("classes", [2, 3])
def test_calibration_repairs_overconfident_probabilities(method, classes):
    x, y = _data(6000, classes)
    y = np.where(np.random.default_rng(1).random(6000) < 0.25, (y + 1) % classes, y)
    base = ml.GaussianNB()

    class Overconfident(ml.GaussianNB):
        def predict_proba(self, x):
            p = super().predict_proba(x) ** 6
            return p / p.sum(1, keepdims=True)

    raw = Overconfident().fit(x[:3000], y[:3000]).predict_proba(x[3000:])
    m = ml.CalibratedClassifier(Overconfident(), method, random_state=0).fit(x[:3000], y[:3000])
    p = m.predict_proba(x[3000:])
    np.testing.assert_allclose(p.sum(1), 1)
    assert metrics.calibration_error(y[3000:], p) < 0.5 * metrics.calibration_error(y[3000:], raw)
    assert metrics.log_loss(y[3000:], p) < metrics.log_loss(y[3000:], raw)
    if method == "temperature":
        np.testing.assert_array_equal(m.predict(x), base.fit(x[:3000], y[:3000]).predict(x))


def test_calibration_metrics():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    p = rng.uniform(size=500)
    y = (rng.random(500) < p).astype(int)
    assert metrics.brier_score(y, p) == pytest.approx(sk.brier_score_loss(y, p))
    assert metrics.brier_score([0, 2], np.eye(3)[[0, 1]]) == 1.0
    assert metrics.calibration_error([1, 1, 0, 0], [0.75] * 4) == pytest.approx(0.25)
    assert metrics.calibration_error([1, 1, 1, 0], [0.75] * 4) == pytest.approx(0)
    with pytest.raises(ValueError, match="probabilities"):
        metrics.calibration_error([0, 1], [3.0, -1.0])


# -- Gaussian processes -------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kernel", ["rbf", "matern32", "matern52"])
def test_gaussian_process_matches_scikit_learn(kernel):
    gp = pytest.importorskip("sklearn.gaussian_process")
    k = gp.kernels
    rng = np.random.default_rng(0)
    x, xt = rng.uniform(-2, 2, (60, 2)), rng.uniform(-2, 2, (20, 2))
    y = np.sin(2 * x[:, 0]) + 0.1 * rng.normal(size=60)

    def kern(scales):
        return k.RBF(scales) if kernel == "rbf" else k.Matern(scales, nu=int(kernel[-2]) / 2)

    shape = kern([0.7, 1.5])
    theirs = gp.GaussianProcessRegressor(1.3 ** 2 * shape, alpha=0.02, optimizer=None, normalize_y=True).fit(x, y)
    ours = ml.GaussianProcessRegressor(kernel, [0.7, 1.5], 1.3, 0.02, optimize=False).fit(x, y)
    for a, b in zip(ours.predict(xt, return_std=True), theirs.predict(xt, return_std=True)):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)
    assert ours.log_marginal_likelihood_ == pytest.approx(theirs.log_marginal_likelihood_value_, rel=1e-6)

    t = (y - y.mean()) / y.std()  # the gradient, against central differences
    theta = np.log([1.7, 0.05, 0.7, 1.5])
    _, g = ours._likelihood(theta, x, t)
    for i in range(4):
        e = 1e-5 * np.eye(4)[i]
        slope = (ours._likelihood(theta + e, x, t)[0] - ours._likelihood(theta - e, x, t)[0]) / 2e-5
        assert g[i] == pytest.approx(slope, rel=1e-5)

    fitted = ml.GaussianProcessRegressor(kernel, [1.0, 1.0]).fit(x, y)
    best = gp.GaussianProcessRegressor(1.0 * kern([1, 1]) + k.WhiteKernel(0.01, (1e-10, 1e10)), normalize_y=True)
    best.fit(x, y)
    assert fitted.log_marginal_likelihood_ > best.log_marginal_likelihood_value_ - 0.05
    assert fitted.length_scale_[1] > 3 * fitted.length_scale_[0]  # the second feature does not matter
    assert fitted.score(xt, np.sin(2 * xt[:, 0])) > 0.95


# -- density ------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["full", "diag"])
def test_gaussian_mixture_matches_scikit_learn(kind):
    sk = pytest.importorskip("sklearn.mixture")
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=(300, 2)) @ [[1, 0.6], [0, 0.4]], rng.normal(size=(200, 2)) * 0.5 + [5, 3]])
    ours = ml.GaussianMixture(2, kind, tol=1e-8, random_state=0).fit(x)
    theirs = sk.GaussianMixture(2, covariance_type=kind, tol=1e-8, random_state=0).fit(x)
    order = np.argsort(theirs.means_[:, 0])[np.argsort(np.argsort(ours.means_[:, 0]))]
    np.testing.assert_allclose(ours.means_, theirs.means_[order], atol=1e-3)
    np.testing.assert_allclose(ours.covariances_, theirs.covariances_[order], atol=1e-3)
    np.testing.assert_allclose(ours.score_samples(x), theirs.score_samples(x), atol=1e-3)
    assert ours.bic(x) == pytest.approx(theirs.bic(x), rel=1e-5)
    assert ours.aic(x) == pytest.approx(theirs.aic(x), rel=1e-5)
    assert ours.converged_ and (ours.predict(x[300:]) == ours.predict(x[300:])[0]).mean() > 0.99
    drawn, labels = ours.sample(20000, random_state=0)
    np.testing.assert_allclose(drawn[labels == 0].mean(0), ours.means_[0], atol=0.05)
    np.testing.assert_allclose(np.bincount(labels) / 20000, ours.weights_, atol=0.02)
    assert ours.bic(x) < ml.GaussianMixture(1, kind).fit(x).bic(x)


def test_isolation_forest_finds_outliers_like_scikit_learn():
    sk = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=(980, 4)), rng.uniform(-6, 6, (20, 4))])
    truth = np.arange(1000) >= 980
    ours = ml.IsolationForest(random_state=0).fit(x)
    theirs = sk.IsolationForest(random_state=0).fit(x)
    assert metrics.roc_auc_score(truth, -ours.score_samples(x)) > 0.97
    np.testing.assert_allclose(ours.score_samples(x), theirs.score_samples(x), atol=0.06)
    assert (ml.IsolationForest(contamination=0.02, random_state=0).fit_predict(x) == -1).sum() == 20
    ml.IsolationForest(random_state=0).fit(np.ones((10, 2))).predict(np.ones((1, 2)))  # nothing to split


# -- preprocessing ------------------------------------------------------------------------------------- #
def test_mixed_tables_through_a_pipeline():
    table = np.array([[1.0, "red", 10], [np.nan, "blue", 20], [3.0, None, 30], [4.0, "red", 40]] * 10, dtype=object)
    y = np.array([0, 1, 1, 0] * 10)
    numbers = ml.Pipeline([("fill", ml.SimpleImputer("median", add_indicator=True)), ("scale", ml.StandardScaler())])
    text = ml.Pipeline([("fill", ml.SimpleImputer("constant", "none")), ("hot", ml.OneHotEncoder())])
    columns = ml.ColumnTransformer([("n", numbers, [0]), ("t", text, [1])], remainder="passthrough")
    out = columns.fit_transform(table)
    assert out.dtype == np.float64 and out.shape == (40, 2 + 3 + 1)
    np.testing.assert_array_equal(out[:4, -1], [10, 20, 30, 40])
    np.testing.assert_allclose(out, columns.transform(table))
    model = ml.Pipeline([("columns", columns), ("tree", ml.DecisionTreeClassifier())])
    assert ml.cross_val_score(model, table, y, cv=2).mean() == 1
    with pytest.raises(ValueError, match="data frame"):
        ml.ColumnTransformer([("a", "passthrough", ["age"])]).fit(table)
    with pytest.raises(ValueError, match="only missing"):
        ml.SimpleImputer().fit([[np.nan], [np.nan]])


def test_scalers_and_imputers_match_scikit_learn():
    pre, imp = pytest.importorskip("sklearn.preprocessing"), pytest.importorskip("sklearn.impute")
    x, _ = _data(200)
    np.testing.assert_allclose(ml.RobustScaler().fit_transform(x), pre.RobustScaler().fit_transform(x))
    s = ml.RobustScaler().fit(x)
    np.testing.assert_allclose(s.inverse_transform(s.transform(x)), x)
    x, _ = _data(200, missing=0.2)
    for strategy in ("mean", "median", "most_frequent"):
        np.testing.assert_allclose(ml.SimpleImputer(strategy, add_indicator=True).fit_transform(np.round(x)),
                                   imp.SimpleImputer(strategy=strategy, add_indicator=True).fit_transform(np.round(x)))
