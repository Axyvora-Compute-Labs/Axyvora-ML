# Classical machine learning (`axyvora.ml`)

scikit-learn style estimators implemented with NumPy (logistic regression uses Axyvora's autograd and L-BFGS).
Every estimator has `fit`, `predict` (and `predict_proba` / `transform` where meaningful), `score`,
`get_params` / `set_params`, and accepts NumPy arrays, lists or tensors.

| Family | Estimators |
|---|---|
| Linear models | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` (coordinate descent), `LogisticRegression` (multinomial, L2) |
| Neighbours | `KNeighborsClassifier`, `KNeighborsRegressor` (uniform / distance weights) |
| Bayesian | `GaussianNB` |
| Trees & ensembles | `DecisionTreeClassifier` (gini / entropy), `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `GradientBoostingRegressor`, `GradientBoostingClassifier` (binary and multiclass, Newton leaf updates) — all with `feature_importances_` |
| Histogram boosting | `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` (squared error, median, quantiles): missing values, sample weights, early stopping |
| Uncertainty | `ConformalRegressor`, `ConformalClassifier`, `CalibratedClassifier` (sigmoid, isotonic, temperature), `IsotonicRegression`, `GaussianProcessRegressor` |
| Density, anomalies | `GaussianMixture` (full, diagonal), `IsolationForest` |
| Clustering | `KMeans` (k-means++, `n_init` restarts), `DBSCAN` |
| Decomposition | `PCA` (int, variance fraction or all components; whitening) |
| Preprocessing | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `SimpleImputer`, `ColumnTransformer`, `LabelEncoder`, `OneHotEncoder`, `PolynomialFeatures` |
| Model selection | `train_test_split` (stratified), `KFold`, `StratifiedKFold`, `cross_val_score`, `GridSearchCV`, `Pipeline`, `clone` |

```python
from axyvora import ml

pipe = ml.Pipeline([("scale", ml.StandardScaler()), ("clf", ml.LogisticRegression(C=0.5))])
scores = ml.cross_val_score(pipe, X, y, cv=ml.StratifiedKFold(5))
search = ml.GridSearchCV(ml.RandomForestClassifier(), {"max_depth": [4, 8, None]}, cv=3).fit(X, y)
```

Trees use a vectorised CART split search (sorted cumulative statistics per feature); they are intended for
small and medium datasets (up to ~10^5 rows).

## Tables with missing values and text

```python
import numpy as np
from axyvora import ml

X = np.array([[34, "red"], [np.nan, "blue"], [51, None], [29, "red"]] * 50, dtype=object)
y = np.array([0, 1, 1, 0] * 50)
text = ml.Pipeline([("fill", ml.SimpleImputer("constant", "none")), ("hot", ml.OneHotEncoder())])
columns = ml.ColumnTransformer([("numbers", "passthrough", [0]), ("text", text, [1])])
model = ml.Pipeline([("columns", columns), ("boost", ml.HistGradientBoostingClassifier(max_iter=50))]).fit(X, y)
print(model.score(X, y))                                      # 1.0
```

Histogram boosting is the first choice for tables. It needs no scaling, and a missing number is information: every
split learns the side it goes to. With the same bins it grows the same trees as scikit-learn's estimators of that name
for the squared error and the log loss (`tests/test_ml_advanced.py`). On 40,000 rows with 20 features (Apple M2 in Low
Power Mode, median of 3 alternating rounds, scaled to 100 trees) it takes 4.0 s, against 64 s for
`GradientBoostingRegressor` with depth 5 here and 1.3 s for scikit-learn's compiled code.

## How sure is the model?

```python
import numpy as np
from axyvora import metrics, ml

rng = np.random.default_rng(0)
X = rng.uniform(0, 4, (3000, 1))
y = np.sin(X[:, 0]) + rng.normal(size=3000) * (0.05 + 0.3 * X[:, 0])

low, high = (ml.HistGradientBoostingRegressor(loss="quantile", quantile=q) for q in (0.05, 0.95))
model = ml.ConformalRegressor((low, high), alpha=0.1, random_state=0).fit(X[:2000], y[:2000])
band = model.predict_interval(X[2000:])                       # contains 90% of new values, or more
print(((band[:, 0] <= y[2000:]) & (y[2000:] <= band[:, 1])).mean())

label = (y > 0.5).astype(int)
clf = ml.CalibratedClassifier(ml.GaussianNB(), "isotonic").fit(X[:2000], label[:2000])
print(metrics.calibration_error(label[2000:], clf.predict_proba(X[2000:])))
```

* **Conformal prediction** promises coverage for any model and distribution, on average over new rows. It needs new
  rows that come from the same source as the calibration rows: not after drift, and not for time series.
* **Calibration** makes a predicted 80% right 80% of the time. `metrics.calibration_error` and `metrics.brier_score`
  measure it.
* **`GaussianProcessRegressor`** gives a standard deviation for every point and suits up to a few thousand rows.
* **`IsolationForest`** and `GaussianMixture.score_samples` find unusual rows without labels.
