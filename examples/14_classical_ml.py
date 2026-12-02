"""Classical machine learning with ``axyvora.ml`` (scikit-learn style API).

Pipelines, cross-validation, grid search, linear models, trees, ensembles,
boosting, clustering and dimensionality reduction on synthetic data.
Run: python examples/14_classical_ml.py
"""

import numpy as np

from axyvora import metrics, ml
from axyvora.data import datasets

x, y = datasets.make_classification(1200, n_features=20, n_informative=6, n_classes=3, class_sep=1.2, seed=0)
x_tr, x_te, y_tr, y_te = ml.train_test_split(x, y, test_size=0.25, random_state=0, stratify=y)

print("== classification (20 features, 3 classes)")
models = {
    "logistic regression": ml.Pipeline([("scale", ml.StandardScaler()), ("clf", ml.LogisticRegression(C=1.0))]),
    "k-nearest neighbours": ml.Pipeline([("scale", ml.StandardScaler()), ("clf", ml.KNeighborsClassifier(7))]),
    "gaussian naive bayes": ml.GaussianNB(),
    "decision tree": ml.DecisionTreeClassifier(max_depth=8, random_state=0),
    "random forest": ml.RandomForestClassifier(n_estimators=60, random_state=0),
    "gradient boosting": ml.GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=0),
}
results = {}
for name, model in models.items():
    model.fit(x_tr, y_tr)
    results[name] = model.score(x_te, y_te)
    print(f"  {name:<22} test accuracy {results[name]:.3f}")

cv = ml.cross_val_score(ml.RandomForestClassifier(n_estimators=30, random_state=0), x, y, cv=ml.StratifiedKFold(5))
print(f"  random forest 5-fold CV: {cv.mean():.3f} +/- {cv.std():.3f}")
search = ml.GridSearchCV(ml.KNeighborsClassifier(), {"n_neighbors": [1, 5, 15], "weights": ["uniform", "distance"]},
                         cv=3).fit(ml.StandardScaler().fit_transform(x_tr), y_tr)
print(f"  grid search best params: {search.best_params_} (cv acc {search.best_score_:.3f})")
importances = models["random forest"].feature_importances_
print(f"  top-5 features by forest importance: {np.argsort(-importances)[:5].tolist()}")

print("== regression (Friedman #1)")
xr, yr = datasets.make_friedman1(800, noise=1.0, seed=0)
xr_tr, xr_te, yr_tr, yr_te = ml.train_test_split(xr, yr, test_size=0.25, random_state=0)
for name, model in {
    "linear regression": ml.LinearRegression(),
    "ridge (poly-2)": ml.Pipeline([("poly", ml.PolynomialFeatures(2)), ("ridge", ml.Ridge(alpha=1.0))]),
    "lasso": ml.Lasso(alpha=0.05),
    "random forest": ml.RandomForestRegressor(n_estimators=60, random_state=0),
    "gradient boosting": ml.GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=0),
}.items():
    model.fit(xr_tr, yr_tr)
    print(f"  {name:<22} test R^2 {model.score(xr_te, yr_te):.3f}")

print("== unsupervised")
xb, yb = datasets.make_blobs(600, centers=4, cluster_std=1.2, seed=3)
km = ml.KMeans(4, random_state=0).fit(xb)
print(f"  k-means inertia {km.inertia_:.1f}, silhouette {metrics.silhouette_score(xb, km.labels_):.3f}")
xm, _ = datasets.make_moons(400, noise=0.06, seed=0)
print(f"  DBSCAN on two moons found {ml.DBSCAN(eps=0.2, min_samples=5).fit(xm).n_clusters_} clusters")
pca = ml.PCA(0.9).fit(x)
print(f"  PCA keeps {pca.n_components_} of 20 dims for 90% variance; "
      f"first 3 ratios {np.round(pca.explained_variance_ratio_[:3], 3).tolist()}")
assert max(results.values()) > 0.75  # chance level is 0.33
