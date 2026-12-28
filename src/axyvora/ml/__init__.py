"""Classical machine learning (``axyvora.ml``) with scikit-learn style estimators.

Every estimator implements ``fit`` / ``predict`` (and ``predict_proba`` /
``transform`` where meaningful), ``score``, ``get_params`` / ``set_params``.
Inputs may be NumPy arrays, lists or Axyvora tensors.
"""

from .base import BaseEstimator, NotFittedError, clone
from .boosting import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from .cluster import DBSCAN, KMeans
from .decomposition import PCA
from .density import GaussianMixture, IsolationForest
from .linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from .naive_bayes import GaussianNB
from .neighbors import KNeighborsClassifier, KNeighborsRegressor
from .preprocessing import (
    ColumnTransformer,
    GridSearchCV,
    KFold,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    Pipeline,
    PolynomialFeatures,
    RobustScaler,
    SimpleImputer,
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
from .uncertainty import (
    CalibratedClassifier,
    ConformalClassifier,
    ConformalRegressor,
    GaussianProcessRegressor,
    IsotonicRegression,
)

__all__ = [
    "BaseEstimator", "NotFittedError", "clone", "LinearRegression", "Ridge", "Lasso", "ElasticNet",
    "LogisticRegression", "KMeans", "DBSCAN", "PCA", "KNeighborsClassifier", "KNeighborsRegressor", "GaussianNB",
    "DecisionTreeClassifier", "DecisionTreeRegressor", "RandomForestClassifier", "RandomForestRegressor",
    "GradientBoostingRegressor", "GradientBoostingClassifier", "StandardScaler", "MinMaxScaler", "LabelEncoder",
    "OneHotEncoder", "PolynomialFeatures", "train_test_split", "KFold", "StratifiedKFold", "cross_val_score",
    "Pipeline", "GridSearchCV", "HistGradientBoostingClassifier", "HistGradientBoostingRegressor", "GaussianMixture",
    "IsolationForest", "ConformalRegressor", "ConformalClassifier", "CalibratedClassifier", "IsotonicRegression",
    "GaussianProcessRegressor", "SimpleImputer", "RobustScaler", "ColumnTransformer",
]
