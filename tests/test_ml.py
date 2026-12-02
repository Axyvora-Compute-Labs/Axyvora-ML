"""Classical ML estimators."""

import numpy as np
import pytest

import axyvora as ax
from axyvora import ml
from axyvora.data import datasets


def test_linear_regression_recovers_coefficients():
    x, y, coef = datasets.make_regression(100, 4, noise=0.0, bias=3.0, seed=0, return_coef=True)
    m = ml.LinearRegression().fit(x, y)
    np.testing.assert_allclose(m.coef_, coef, rtol=1e-4)
    assert m.intercept_ == pytest.approx(3.0, abs=1e-3)
    assert m.score(x, y) == pytest.approx(1.0)


def test_ridge_matches_closed_form_and_shrinks():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 3))
    y = x @ np.array([1.0, -2.0, 0.5]) + rng.standard_normal(50) * 0.1
    m = ml.Ridge(alpha=10.0, fit_intercept=False).fit(x, y)
    np.testing.assert_allclose(m.coef_, np.linalg.solve(x.T @ x + 10 * np.eye(3), x.T @ y), rtol=1e-10)
    assert np.linalg.norm(m.coef_) < np.linalg.norm(ml.LinearRegression(fit_intercept=False).fit(x, y).coef_)


def test_lasso_is_sparse():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200, 10))
    y = 3 * x[:, 0] - 2 * x[:, 1] + rng.standard_normal(200) * 0.1
    m = ml.Lasso(alpha=0.1).fit(x, y)
    assert np.sum(np.abs(m.coef_) > 1e-8) == 2
    assert m.coef_[0] == pytest.approx(2.9, abs=0.1)
    assert ml.Lasso(alpha=100.0).fit(x, y).coef_.tolist() == [0.0] * 10
    en = ml.ElasticNet(alpha=0.1, l1_ratio=0.5).fit(x, y)
    assert en.score(x, y) > 0.95


def test_logistic_regression_optimality_and_accuracy():
    x, y = datasets.make_blobs(300, centers=3, cluster_std=1.5, seed=0)
    m = ml.LogisticRegression(C=1.0).fit(x, y)
    assert m.score(x, y) > 0.95
    p = m.predict_proba(x)
    np.testing.assert_allclose(p.sum(1), 1.0)
    # gradient of the penalised objective is ~0 at the solution
    n = len(y)
    onehot = np.eye(3)[y]
    grad_w = (p - onehot).T @ x / n + m.coef_ / (1.0 * n)
    assert np.abs(grad_w).max() < 1e-4
    xb, yb = datasets.make_moons(200, noise=0.1, seed=0)
    assert ml.LogisticRegression().fit(xb, yb).score(xb, yb) > 0.8


def test_kmeans_and_dbscan():
    x, y = datasets.make_blobs(300, centers=[[0, 0], [8, 8], [-8, 8]], cluster_std=0.6, seed=0)
    km = ml.KMeans(3, random_state=0).fit(x)
    # each true cluster maps to exactly one k-means cluster
    for c in range(3):
        assert len(np.unique(km.labels_[y == c])) == 1
    assert len(np.unique(km.labels_)) == 3
    np.testing.assert_array_equal(km.predict(x), km.labels_)
    xm, ym = datasets.make_moons(300, noise=0.05, seed=0)
    db = ml.DBSCAN(eps=0.2, min_samples=5).fit(xm)
    assert db.n_clusters_ == 2
    labels = db.labels_
    for c in range(2):
        assert len(np.unique(labels[(ym == c) & (labels >= 0)])) == 1


def test_pca():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((200, 2)) * [5.0, 1.0]
    x = np.concatenate([z, 0.01 * rng.standard_normal((200, 3))], 1) @ np.linalg.qr(rng.standard_normal((5, 5)))[0]
    p = ml.PCA(2).fit(x)
    assert p.explained_variance_ratio_.sum() > 0.99
    np.testing.assert_allclose(p.components_ @ p.components_.T, np.eye(2), atol=1e-10)
    full = ml.PCA().fit(x)
    np.testing.assert_allclose(full.inverse_transform(full.transform(x)), x, atol=1e-10)
    assert ml.PCA(0.95).fit(x).n_components_ <= 2
    w = ml.PCA(2, whiten=True).fit(x).transform(x)
    np.testing.assert_allclose(w.std(0, ddof=1), [1.0, 1.0], rtol=1e-6)


def test_knn_and_naive_bayes():
    x, y = datasets.make_blobs(200, centers=3, cluster_std=1.0, seed=2)
    knn = ml.KNeighborsClassifier(5, weights="distance").fit(x, y)
    assert knn.score(x, y) == 1.0
    d, i = knn.kneighbors(x[:5])
    assert np.all(np.diff(d, axis=1) >= 0) and np.all(d[:, 0] == 0)
    assert ml.GaussianNB().fit(x, y).score(x, y) > 0.95
    xr, yr = datasets.make_friedman1(300, seed=0)
    assert ml.KNeighborsRegressor(5).fit(xr, yr).score(xr, yr) > 0.7


def test_decision_trees():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(400, 2))
    y = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).astype(int)  # XOR: not linearly separable
    t = ml.DecisionTreeClassifier(max_depth=4).fit(x, y)
    assert t.score(x, y) > 0.97
    assert t.get_depth() <= 4
    assert t.feature_importances_.sum() == pytest.approx(1.0)
    proba = t.predict_proba(x)
    np.testing.assert_allclose(proba.sum(1), 1.0)
    full = ml.DecisionTreeClassifier(criterion="entropy").fit(x, y)
    assert full.score(x, y) == 1.0
    xs = np.linspace(0, 1, 100)[:, None]
    ys = np.where(xs[:, 0] < 0.5, 1.0, 3.0)
    r = ml.DecisionTreeRegressor(max_depth=1).fit(xs, ys)
    np.testing.assert_allclose(r.predict(np.array([[0.2], [0.8]])), [1.0, 3.0])


def test_forests_and_boosting():
    x, y = datasets.make_moons(300, noise=0.2, seed=0)
    xtr, xte, ytr, yte = ml.train_test_split(x, y, test_size=0.3, random_state=0)
    rf = ml.RandomForestClassifier(n_estimators=30, random_state=0).fit(xtr, ytr)
    assert rf.score(xte, yte) > 0.85
    gbc = ml.GradientBoostingClassifier(n_estimators=60, random_state=0).fit(xtr, ytr)
    assert gbc.score(xte, yte) > 0.85
    xb, yb = datasets.make_blobs(300, centers=3, cluster_std=2.0, seed=1)
    assert ml.GradientBoostingClassifier(n_estimators=40).fit(xb, yb).score(xb, yb) > 0.9
    xr, yr = datasets.make_friedman1(400, noise=0.5, seed=0)
    xtr, xte, ytr, yte = ml.train_test_split(xr, yr, test_size=0.25, random_state=0)
    gbr = ml.GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=0).fit(xtr, ytr)
    assert gbr.score(xte, yte) > 0.8
    assert gbr.train_score_[-1] < gbr.train_score_[0]
    rfr = ml.RandomForestRegressor(n_estimators=30, random_state=0).fit(xtr, ytr)
    assert rfr.score(xte, yte) > 0.6


def test_preprocessing_and_model_selection():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 3)) * [1, 10, 100] + [5, -5, 50]
    s = ml.StandardScaler().fit(x)
    z = s.transform(x)
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(0), 1, atol=1e-12)
    np.testing.assert_allclose(s.inverse_transform(z), x)
    mm = ml.MinMaxScaler((-1, 1)).fit_transform(x)
    assert mm.min() == pytest.approx(-1) and mm.max() == pytest.approx(1)
    le = ml.LabelEncoder().fit(["cat", "dog", "cat", "bird"])
    assert le.transform(["dog", "bird"]).tolist() == [2, 0]
    assert le.inverse_transform([1]).tolist() == ["cat"]
    oh = ml.OneHotEncoder().fit_transform(np.array([["a"], ["b"], ["a"]]))
    assert oh.tolist() == [[1, 0], [0, 1], [1, 0]]
    pf = ml.PolynomialFeatures(2).fit_transform(np.array([[2.0, 3.0]]))
    assert pf.tolist() == [[1, 2, 3, 4, 6, 9]]
    y = np.array([0] * 80 + [1] * 20)
    xtr, xte, ytr, yte = ml.train_test_split(x, y, test_size=0.25, random_state=0, stratify=y)
    assert len(xte) == 25 and yte.mean() == pytest.approx(0.2)
    folds = list(ml.KFold(5, shuffle=True, random_state=0).split(x))
    assert sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(100))
    for tr, te in ml.StratifiedKFold(4).split(x, y):
        assert y[te].mean() == pytest.approx(0.2)
    xb, yb = datasets.make_blobs(120, centers=2, seed=3)
    scores = ml.cross_val_score(ml.LogisticRegression(), xb, yb, cv=4)
    assert scores.shape == (4,) and scores.mean() > 0.9
    pipe = ml.Pipeline([("scale", ml.StandardScaler()), ("clf", ml.KNeighborsClassifier(3))]).fit(xb, yb)
    assert pipe.score(xb, yb) > 0.9
    gs = ml.GridSearchCV(ml.KNeighborsClassifier(), {"n_neighbors": [1, 15]}, cv=3).fit(xb, yb)
    assert gs.best_params_["n_neighbors"] in (1, 15) and len(gs.cv_results_) == 2
    assert "n_neighbors=3" in repr(ml.KNeighborsClassifier(3))
    with pytest.raises(ml.NotFittedError):
        ml.PCA().transform(x)


def test_estimators_accept_tensors():
    x, y = datasets.make_blobs(60, centers=2, seed=0)
    m = ml.GaussianNB().fit(ax.tensor(x), ax.tensor(y))
    assert m.predict(ax.tensor(x)).shape == (60,)
