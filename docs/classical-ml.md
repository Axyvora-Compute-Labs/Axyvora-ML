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
| Clustering | `KMeans` (k-means++, `n_init` restarts), `DBSCAN` |
| Decomposition | `PCA` (int, variance fraction or all components; whitening) |
| Preprocessing | `StandardScaler`, `MinMaxScaler`, `LabelEncoder`, `OneHotEncoder`, `PolynomialFeatures` |
| Model selection | `train_test_split` (stratified), `KFold`, `StratifiedKFold`, `cross_val_score`, `GridSearchCV`, `Pipeline`, `clone` |

```python
from axyvora import ml

pipe = ml.Pipeline([("scale", ml.StandardScaler()), ("clf", ml.LogisticRegression(C=0.5))])
scores = ml.cross_val_score(pipe, X, y, cv=ml.StratifiedKFold(5))
search = ml.GridSearchCV(ml.RandomForestClassifier(), {"max_depth": [4, 8, None]}, cv=3).fit(X, y)
```

Trees use a vectorised CART split search (sorted cumulative statistics per feature); they are intended for
small and medium datasets (up to ~10^5 rows).
