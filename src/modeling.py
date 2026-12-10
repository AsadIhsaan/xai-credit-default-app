"""Preprocessing pipelines and model definitions.

All learned preprocessing (scaling, one-hot encoding) sits *inside* a sklearn
Pipeline, so cross-validation refits it on each training fold only (no leakage).
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import CATEGORICAL, NUMERIC, RANDOM_STATE


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    num = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("num", num, NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def make_pipelines() -> dict:
    """The three candidate model families with their hyperparameter grids."""
    return {
        "logistic_regression": (
            Pipeline([
                ("prep", make_preprocessor(scale_numeric=True)),
                ("model", LogisticRegression(max_iter=2000)),
            ]),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            Pipeline([
                ("prep", make_preprocessor(scale_numeric=False)),
                ("model", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)),
            ]),
            {
                "model__max_depth": [6, 10, None],
                "model__min_samples_leaf": [1, 5, 20],
                "model__max_features": ["sqrt", 0.5],
            },
        ),
        "xgboost": (
            Pipeline([
                ("prep", make_preprocessor(scale_numeric=False)),
                ("model", XGBClassifier(
                    objective="binary:logistic", eval_metric="logloss",
                    tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE)),
            ]),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.03, 0.1],
                "model__subsample": [0.8, 1.0],
            },
        ),
    }
