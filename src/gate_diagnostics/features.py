"""Shared feature engineering for question-level and mock-level GATE logs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gate_diagnostics.constants import Q_TYPE_SPECS

DIFFICULTY_WEIGHT = {"Easy": 1.0, "Medium": 0.65, "Hard": 0.35}


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return np.where(denominator > 0, numerator / denominator, 0.0)


def engineer_question_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of question-level attempt data with engineered ML features."""
    out = df.copy()

    expected_time = out["q_type"].map(
        lambda qt: Q_TYPE_SPECS.get(qt, {}).get("expected_time_sec", 120.0)
    )
    max_marks = out["q_type"].map(
        lambda qt: Q_TYPE_SPECS.get(qt, {}).get("max_marks", 1.0)
    )
    neg_penalty = out["q_type"].map(
        lambda qt: Q_TYPE_SPECS.get(qt, {}).get("neg_penalty", 0.0)
    )

    if "max_marks" not in out.columns:
        out["max_marks"] = max_marks
    if "neg_penalty" not in out.columns:
        out["neg_penalty"] = neg_penalty
    out["expected_time_sec"] = expected_time

    out["time_ratio"] = _safe_div(out["time_spent_sec"], out["expected_time_sec"])
    out["rush_zone_flag"] = (out["test_minute"] >= 150).astype(float)
    diff_w = out["difficulty"].map(DIFFICULTY_WEIGHT).fillna(0.65)
    out["confidence_mismatch"] = out["rolling_topic_acc"] * diff_w
    out["has_trap_flag"] = (out["trap_type"].fillna("None") != "None").astype(float)
    out["is_switched"] = (out["answer_changes"].fillna(0) >= 1).astype(float)
    out["is_fast_attempt"] = (out["time_ratio"] < 0.5).astype(float)

    if "marks_awarded" in out.columns:
        out["marks_lost_opportunity"] = np.where(
            (out["attempted"] == 1) & (out["is_correct"] == 0),
            out["max_marks"] + out["neg_penalty"],
            0.0,
        )
    else:
        out["marks_lost_opportunity"] = 0.0

    return out


def aggregate_mock_summary(attempts_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate question-level logs into one summary row per mock_id."""
    df = engineer_question_features(attempts_df)
    rows: list[dict[str, float | int]] = []

    for mock_id, grp in df.groupby("mock_id", sort=True):
        attempted = grp[grp["attempted"] == 1]
        wrong = attempted[attempted["is_correct"] == 0]
        correct = attempted[attempted["is_correct"] == 1]

        def _acc_for_prefix(prefix: str) -> float:
            sub = attempted[attempted["q_type"].str.startswith(prefix)]
            return float(sub["is_correct"].mean()) if len(sub) > 0 else 0.0

        actual_marks = float(grp["marks_awarded"].sum())
        neg_lost = float(wrong["neg_penalty"].sum())

        if "is_execution_error" in grp.columns:
            exec_wrong = wrong[wrong["is_execution_error"] == 1]
            recoverable_marks = float(exec_wrong["marks_lost_opportunity"].sum())
            exec_error_count = int(len(exec_wrong))
        else:
            recoverable_marks = 0.0
            exec_error_count = 0

        potential_marks = min(100.0, actual_marks + recoverable_marks)

        rows.append(
            {
                "mock_id": int(mock_id),
                "total_questions": int(len(grp)),
                "attempted_count": int(len(attempted)),
                "correct_count": int(len(correct)),
                "wrong_count": int(len(wrong)),
                "mcq_accuracy": _acc_for_prefix("MCQ"),
                "nat_accuracy": _acc_for_prefix("NAT"),
                "msq_accuracy": _acc_for_prefix("MSQ"),
                "negative_marks_lost": round(neg_lost, 4),
                "easy_wrong_marks": round(
                    float(wrong.loc[wrong["difficulty"] == "Easy", "marks_lost_opportunity"].sum()),
                    4,
                ),
                "hard_wrong_marks": round(
                    float(wrong.loc[wrong["difficulty"] == "Hard", "marks_lost_opportunity"].sum()),
                    4,
                ),
                "late_rush_wrong_marks": round(
                    float(wrong.loc[wrong["rush_zone_flag"] == 1, "marks_lost_opportunity"].sum()),
                    4,
                ),
                "answer_switch_wrong_marks": round(
                    float(wrong.loc[wrong["is_switched"] == 1, "marks_lost_opportunity"].sum()),
                    4,
                ),
                "trap_wrong_marks": round(
                    float(wrong.loc[wrong["has_trap_flag"] == 1, "marks_lost_opportunity"].sum()),
                    4,
                ),
                "fast_wrong_marks": round(
                    float(wrong.loc[wrong["is_fast_attempt"] == 1, "marks_lost_opportunity"].sum()),
                    4,
                ),
                "any_signal_wrong_marks": round(
                    float(
                        wrong.loc[
                            (wrong["rush_zone_flag"] == 1)
                            | (wrong["is_switched"] == 1)
                            | (wrong["has_trap_flag"] == 1)
                            | (wrong["is_fast_attempt"] == 1),
                            "marks_lost_opportunity",
                        ].sum()
                    ),
                    4,
                ),
                "avg_rolling_topic_acc": float(attempted["rolling_topic_acc"].mean()),
                "avg_time_spent_sec": float(attempted["time_spent_sec"].mean()),
                "execution_error_count": exec_error_count,
                "actual_marks": round(actual_marks, 4),
                "recoverable_marks": round(recoverable_marks, 4),
                "potential_marks": round(potential_marks, 4),
                "normalized_gate_score": round(
                    float(np.clip(350.0 + actual_marks * 7.2, 0.0, 1000.0)), 2
                ),
            }
        )

    return pd.DataFrame(rows)
