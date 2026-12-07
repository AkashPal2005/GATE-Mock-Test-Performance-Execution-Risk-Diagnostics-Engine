"""Unit and integration tests for GATE Mock Diagnostics Engine."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gate_diagnostics.data_generator import generate_synthetic_gate_data
from gate_diagnostics.diagnostics import apply_mistake_tags, diagnose_mock_test
from gate_diagnostics.features import aggregate_mock_summary, engineer_question_features
from gate_diagnostics.train import train_and_evaluate
import joblib


def test_synthetic_data_matches_gate_pattern() -> None:
    attempts_df, summaries_df = generate_synthetic_gate_data(n_mocks=6, seed=7)
    assert len(summaries_df) == 6
    assert (summaries_df["total_questions"] == 65).all()
    assert (attempts_df["max_marks"].isin([1.0, 2.0])).all()
    per_mock_max = attempts_df.groupby("mock_id")["max_marks"].sum()
    assert (per_mock_max == 100.0).all()


def test_feature_engineering_and_summary_aggregation() -> None:
    attempts_df, _ = generate_synthetic_gate_data(n_mocks=3, seed=11)
    eng = engineer_question_features(attempts_df)
    for col in ("time_ratio", "rush_zone_flag", "confidence_mismatch", "marks_lost_opportunity"):
        assert col in eng.columns
    summary = aggregate_mock_summary(attempts_df)
    assert len(summary) == 3
    assert (summary["potential_marks"] >= summary["actual_marks"]).all()


def test_end_to_end_training_and_diagnostics(tmp_path: Path) -> None:
    report = train_and_evaluate(tmp_path, n_mocks=60, seed=99)
    assert report["classification"]["logistic"]["f1"] > 0.55
    assert report["regression"]["ridge"]["r2"] > 0.45

    clf = joblib.load(tmp_path / "models" / "execution_risk_classifier.joblib")
    reg = joblib.load(tmp_path / "models" / "recoverable_marks_regressor.joblib")

    import pandas as pd

    attempts = pd.read_csv(tmp_path / "data" / "raw" / "question_attempts.csv")
    one_mock = attempts[attempts["mock_id"] == 1].copy()
    diag = diagnose_mock_test(one_mock, clf, reg)

    assert diag["mock_id"] == 1
    assert diag["potential_marks"] >= diag["actual_marks"]
    assert diag["recoverable_marks_reg"] is not None
    assert len(diag["action_rules"]) >= 1

    wrong_qs = diag["flagged_questions"]["question_num"].tolist()
    if len(wrong_qs) >= 2:
        tagged_df = apply_mistake_tags(
            one_mock,
            {
                int(wrong_qs[0]): {"mistake_reason": "Unit / % vs Decimal Slip"},
                int(wrong_qs[1]): {"mistake_reason": "Marked Wrong Option (Known Answer)"},
            },
        )
        tagged_diag = diagnose_mock_test(tagged_df, clf, reg)
        triggers = set(tagged_diag["trigger_breakdown"]["trigger"].tolist())
        assert "Unit / % vs Decimal Slip" in triggers
        assert "Marked Wrong Option (Known Answer)" in triggers
        assert not tagged_diag["trigger_subject_breakdown"].empty
        assert "subjects" in tagged_diag["trigger_breakdown"].columns
        assert tagged_diag["predicted_execution_error_count"] >= 2

