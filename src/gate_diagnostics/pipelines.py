"""Scikit-learn preprocessing and model pipelines for GATE diagnostics."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from gate_diagnostics.constants import (
    CLF_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES,
    REG_NUMERIC_FEATURES,
)


def build_classifier_preprocessor() -> ColumnTransformer:
    """ColumnTransformer matching CampusX preprocessing best practices."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, CLF_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CLF_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_classifier_pipeline(model_type: str = "logistic") -> Pipeline:
    """Build a full preprocessing + classification Pipeline for execution-risk detection."""
    estimators = {
        "logistic": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            C=1.0,
            random_state=42,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
        ),
    }
    if model_type not in estimators:
        raise ValueError(f"Unsupported classifier model_type: {model_type}")

    return Pipeline(
        steps=[
            ("preprocessor", build_classifier_preprocessor()),
            ("model", estimators[model_type]),
        ]
    )


def build_regressor_preprocessor() -> ColumnTransformer:
    """ColumnTransformer for mock-test summary regression features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_pipeline, REG_NUMERIC_FEATURES)],
        remainder="drop",
    )


def build_regressor_pipeline(model_type: str = "ridge") -> Pipeline:
    """Build a full preprocessing + regression Pipeline for recoverable marks prediction."""
    estimators = {
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=5.0),
        "lasso": Lasso(alpha=0.15, max_iter=5000),
        "elasticnet": ElasticNet(alpha=0.15, l1_ratio=0.5, max_iter=5000),
        "poly_ridge": Pipeline(
            steps=[
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("ridge", Ridge(alpha=25.0)),
            ]
        ),
    }
    if model_type not in estimators:
        raise ValueError(f"Unsupported regressor model_type: {model_type}")

    return Pipeline(
        steps=[
            ("preprocessor", build_regressor_preprocessor()),
            ("model", estimators[model_type]),
        ]
    )
