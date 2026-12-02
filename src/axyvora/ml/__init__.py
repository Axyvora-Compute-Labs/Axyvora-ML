"""Classical machine learning (``axyvora.ml``) with scikit-learn style estimators.

Every estimator implements ``fit`` / ``predict`` (and ``predict_proba`` /
``transform`` where meaningful), ``score``, ``get_params`` / ``set_params``.
Inputs may be NumPy arrays, lists or Axyvora tensors.
"""

from .base import BaseEstimator, NotFittedError, clone
from .cluster import DBSCAN, KMeans
from .decomposition import PCA
from .linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from .naive_bayes import GaussianNB
from .neighbors import KNeighborsClassifier, KNeighborsRegressor
from .preprocessing import (
    GridSearchCV,
    KFold,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    Pipeline,
    PolynomialFeatures,
    StandardScaler,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from .tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

__all__ = [
    "BaseEstimator", "NotFittedError", "clone", "LinearRegression", "Ridge", "Lasso", "ElasticNet",
    "LogisticRegression", "KMeans", "DBSCAN", "PCA", "KNeighborsClassifier", "KNeighborsRegressor", "GaussianNB",
    "DecisionTreeClassifier", "DecisionTreeRegressor", "RandomForestClassifier", "RandomForestRegressor",
    "GradientBoostingRegressor", "GradientBoostingClassifier", "StandardScaler", "MinMaxScaler", "LabelEncoder",
    "OneHotEncoder", "PolynomialFeatures", "train_test_split", "KFold", "StratifiedKFold", "cross_val_score",
    "Pipeline", "GridSearchCV",
]
