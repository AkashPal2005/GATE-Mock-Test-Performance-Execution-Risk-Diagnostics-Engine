"""Training, cross-validation, and artifact persistence for GATE Diagnostics models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_score, train_test_split

from gate_diagnostics.constants import (
    CLF_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES,
    REG_NUMERIC_FEATURES,
)
from gate_diagnostics.data_generator import save_synthetic_dataset
from gate_diagnostics.features import aggregate_mock_summary, engineer_question_features
from gate_diagnostics.pipelines import build_classifier_pipeline, build_regressor_pipeline


def _extract_feature_weights(pipeline: Any, top_k: int = 10) -> list[dict[str, float | str]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(model, "coef_"):
        coefs = np.ravel(model.coef_)
    elif hasattr(model, "named_steps") and hasattr(model.named_steps.get("ridge"), "coef_"):
        return []
    elif hasattr(model, "feature_importances_"):
        coefs = np.ravel(model.feature_importances_)
    else:
        return []

    pairs = sorted(
        zip(feature_names, coefs),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:top_k]
    return [
        {"feature": name.replace("num__", "").replace("cat__", ""), "weight": round(float(val), 4)}
        for name, val in pairs
    ]


def train_and_evaluate(
    project_root: Path,
    n_mocks: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Ensure dataset exists, train all models, evaluate without leakage, and save artifacts."""
    raw_dir = project_root / "data" / "raw"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    attempts_path = raw_dir / "question_attempts.csv"
    summaries_path = raw_dir / "mock_summaries.csv"
    if not attempts_path.exists() or not summaries_path.exists():
        save_synthetic_dataset(raw_dir, n_mocks=n_mocks, seed=seed)

    attempts_df = pd.read_csv(attempts_path)
    summaries_df = pd.read_csv(summaries_path)
    if len(summaries_df) == 0:
        summaries_df = aggregate_mock_summary(attempts_df)

    # 1. Question-level Execution-Risk Classifier (wrong attempted questions only)
    engineered_df = engineer_question_features(attempts_df)
    wrong_df = engineered_df[
        (engineered_df["attempted"] == 1) & (engineered_df["is_correct"] == 0)
    ].reset_index(drop=True)

    clf_features = CLF_NUMERIC_FEATURES + CLF_CATEGORICAL_FEATURES
    X_clf = wrong_df[clf_features]
    y_clf = wrong_df["is_execution_error"].astype(int)
    groups = wrong_df["mock_id"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, test_idx = next(gss.split(X_clf, y_clf, groups=groups))
    X_clf_train, X_clf_test = X_clf.iloc[train_idx], X_clf.iloc[test_idx]
    y_clf_train, y_clf_test = y_clf.iloc[train_idx], y_clf.iloc[test_idx]

    gkf = GroupKFold(n_splits=5)
    clf_results: dict[str, Any] = {}
    trained_clfs: dict[str, Any] = {}

    for model_name in ("logistic", "decision_tree", "random_forest"):
        pipe = build_classifier_pipeline(model_name)
        cv_f1 = cross_val_score(
            pipe, X_clf_train, y_clf_train, groups=groups.iloc[train_idx], cv=gkf, scoring="f1"
        )
        pipe.fit(X_clf_train, y_clf_train)
        y_pred = pipe.predict(X_clf_test)
        y_prob = pipe.predict_proba(X_clf_test)[:, 1]
        cm = confusion_matrix(y_clf_test, y_pred).tolist()

        clf_results[model_name] = {
            "accuracy": round(float(accuracy_score(y_clf_test, y_pred)), 4),
            "precision": round(float(precision_score(y_clf_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_clf_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_clf_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_clf_test, y_prob)), 4),
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "confusion_matrix": cm,
            "top_features": _extract_feature_weights(pipe, top_k=10),
        }
        trained_clfs[model_name] = pipe

    # Fit primary Logistic Regression pipeline on full wrong_df for deployment
    primary_clf = build_classifier_pipeline("logistic")
    primary_clf.fit(X_clf, y_clf)
    joblib.dump(primary_clf, models_dir / "execution_risk_classifier.joblib")

    # 2. Mock-level Recoverable Marks Regressor
    X_reg = summaries_df[REG_NUMERIC_FEATURES]
    y_reg = summaries_df["recoverable_marks"]

    X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
        X_reg, y_reg, test_size=0.25, random_state=seed
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)

    reg_results: dict[str, Any] = {}
    for model_name in ("linear", "ridge", "lasso", "elasticnet", "poly_ridge"):
        pipe = build_regressor_pipeline(model_name)
        cv_r2 = cross_val_score(pipe, X_reg_train, y_reg_train, cv=kf, scoring="r2")
        pipe.fit(X_reg_train, y_reg_train)
        y_pred = pipe.predict(X_reg_test)

        reg_results[model_name] = {
            "mae": round(float(mean_absolute_error(y_reg_test, y_pred)), 4),
            "rmse": round(float(root_mean_squared_error(y_reg_test, y_pred)), 4),
            "r2": round(float(r2_score(y_reg_test, y_pred)), 4),
            "cv_r2_mean": round(float(cv_r2.mean()), 4),
            "top_features": _extract_feature_weights(pipe, top_k=8),
        }

    primary_reg = build_regressor_pipeline("ridge")
    primary_reg.fit(X_reg, y_reg)
    joblib.dump(primary_reg, models_dir / "recoverable_marks_regressor.joblib")

    report = {
        "dataset": {
            "n_mocks": int(summaries_df["mock_id"].nunique()),
            "total_question_rows": int(len(attempts_df)),
            "wrong_attempts_rows": int(len(wrong_df)),
            "execution_error_rate_in_wrong": round(float(y_clf.mean()), 4),
        },
        "classification": clf_results,
        "regression": reg_results,
        "primary_models": {
            "classifier": "logistic",
            "regressor": "ridge",
        },
    }

    (models_dir / "metrics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    metrics = train_and_evaluate(root)
    print(json.dumps(metrics["primary_models"], indent=2))
    print("Classifier (Logistic):", metrics["classification"]["logistic"]["f1"], "F1")
    print("Regressor (Ridge):", metrics["regression"]["ridge"]["r2"], "R2")
