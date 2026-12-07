"""Post-mock Diagnostics Engine combining classification probabilities and regression forecasts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gate_diagnostics.constants import (
    CLF_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES,
    REG_NUMERIC_FEATURES,
)
from gate_diagnostics.features import aggregate_mock_summary, engineer_question_features


def _primary_trigger(row: pd.Series) -> str:
    if row["rush_zone_flag"] == 1:
        return "End-of-Test Rush (150-180 min)"
    if row["is_switched"] == 1:
        return "Answer Switching"
    if row["has_trap_flag"] == 1:
        return f"Trap ({row['trap_type']})"
    if row["is_fast_attempt"] == 1:
        return "Impulsive Speeding (<50% exp. time)"
    return "Second-Guessing / Calculation Slip"


def _generate_action_rules(trigger_df: pd.DataFrame, subject_df: pd.DataFrame) -> list[str]:
    rules: list[str] = []
    if not trigger_df.empty:
        top_row = trigger_df.iloc[0]
        trigger_name = str(top_row["trigger"])
        marks = float(top_row["marks_lost"])
        if "Rush" in trigger_name:
            rules.append(
                f"Pacing Rule ({marks:.2f} marks lost): Set a hard checkpoint at minute 140; avoid blind attempts in the final 25 minutes on 2M MCQs."
            )
        elif "Switching" in trigger_name:
            rules.append(
                f"Option-Switch Rule ({marks:.2f} marks lost): Lock your first-instinct MCQ option unless you find a concrete calculation error."
            )
        elif "Trap" in trigger_name:
            rules.append(
                f"Trap-Check Rule ({marks:.2f} marks lost): Underline NOT/EXCEPT keywords and verify units/decimal rounding before saving NAT answers."
            )
        elif "Speeding" in trigger_name:
            rules.append(
                f"10-Second Verification Rule ({marks:.2f} marks lost): Pause 10 seconds to re-read the question stem on sub-45s attempts."
            )

    if not subject_df.empty:
        exec_subjs = subject_df[subject_df["recommendation"] == "Execution Discipline"]
        if not exec_subjs.empty:
            top_subj = exec_subjs.iloc[0]
            rules.append(
                f"{top_subj['subject']} is an execution leak ({top_subj['silly_marks_lost']:.2f} silly marks lost vs {top_subj['conceptual_marks_lost']:.2f} conceptual) — slow down rather than re-reading theory."
            )
        concept_subjs = subject_df[subject_df["recommendation"] == "Concept Revision"]
        if not concept_subjs.empty:
            top_c = concept_subjs.iloc[0]
            rules.append(
                f"{top_c['subject']} shows genuine conceptual gaps ({top_c['conceptual_marks_lost']:.2f} conceptual marks lost) — schedule targeted PYQ revision."
            )

    if not rules:
        rules.append("Clean execution on this mock! Focus on increasing attempt coverage on Medium/Hard topics.")
    return rules


def diagnose_mock_test(
    mock_attempts_df: pd.DataFrame,
    classifier_pipeline: Any,
    regressor_pipeline: Any | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run full silly-mistake and score-recovery diagnostics on one mock test."""
    df = engineer_question_features(mock_attempts_df)
    summary_df = aggregate_mock_summary(df)
    if summary_df.empty:
        raise ValueError("Input mock DataFrame is empty.")
    summary_row = summary_df.iloc[0]

    wrong_mask = (df["attempted"] == 1) & (df["is_correct"] == 0)
    wrong_df = df[wrong_mask].copy()

    if len(wrong_df) > 0:
        clf_cols = CLF_NUMERIC_FEATURES + CLF_CATEGORICAL_FEATURES
        probs = classifier_pipeline.predict_proba(wrong_df[clf_cols])[:, 1]
        wrong_df["silly_prob"] = np.round(probs, 3)
        wrong_df["predicted_silly"] = (probs >= threshold).astype(int)
        wrong_df["primary_trigger"] = wrong_df.apply(_primary_trigger, axis=1)
    else:
        wrong_df["silly_prob"] = pd.Series(dtype=float)
        wrong_df["predicted_silly"] = pd.Series(dtype=int)
        wrong_df["primary_trigger"] = pd.Series(dtype=str)

    silly_df = wrong_df[wrong_df["predicted_silly"] == 1]
    actual_marks = float(summary_row["actual_marks"])
    clf_recoverable = float(silly_df["marks_lost_opportunity"].sum())
    potential_marks = min(100.0, actual_marks + clf_recoverable)

    reg_recoverable: float | None = None
    if regressor_pipeline is not None:
        reg_pred = float(regressor_pipeline.predict(summary_df[REG_NUMERIC_FEATURES])[0])
        reg_recoverable = max(0.0, round(reg_pred, 2))

    # Trigger breakdown
    if len(silly_df) > 0:
        trigger_df = (
            silly_df.groupby("primary_trigger", as_index=False)
            .agg(
                count=("question_num", "count"),
                marks_lost=("marks_lost_opportunity", "sum"),
            )
            .rename(columns={"primary_trigger": "trigger"})
            .sort_values("marks_lost", ascending=False)
            .reset_index(drop=True)
        )
        trigger_df["marks_lost"] = trigger_df["marks_lost"].round(2)
    else:
        trigger_df = pd.DataFrame(columns=["trigger", "count", "marks_lost"])

    # Subject-level Execution vs Concept matrix
    subj_rows: list[dict[str, Any]] = []
    for subj, grp in wrong_df.groupby("subject"):
        s_lost = float(grp.loc[grp["predicted_silly"] == 1, "marks_lost_opportunity"].sum())
        c_lost = float(grp.loc[grp["predicted_silly"] == 0, "marks_lost_opportunity"].sum())
        rec = "Execution Discipline" if s_lost > c_lost else "Concept Revision"
        subj_rows.append(
            {
                "subject": subj,
                "wrong_count": int(len(grp)),
                "silly_count": int((grp["predicted_silly"] == 1).sum()),
                "conceptual_count": int((grp["predicted_silly"] == 0).sum()),
                "silly_marks_lost": round(s_lost, 2),
                "conceptual_marks_lost": round(c_lost, 2),
                "recommendation": rec,
            }
        )
    subject_df = pd.DataFrame(subj_rows)
    if not subject_df.empty:
        subject_df = subject_df.sort_values(
            ["silly_marks_lost", "conceptual_marks_lost"], ascending=False
        ).reset_index(drop=True)

    flagged_cols = [
        "question_num",
        "subject",
        "q_type",
        "difficulty",
        "time_spent_sec",
        "test_minute",
        "answer_changes",
        "trap_type",
        "marks_lost_opportunity",
        "silly_prob",
        "predicted_silly",
        "primary_trigger",
    ]
    flagged_questions = (
        wrong_df[flagged_cols]
        .sort_values(["predicted_silly", "silly_prob", "marks_lost_opportunity"], ascending=False)
        .reset_index(drop=True)
    )

    rules = _generate_action_rules(trigger_df, subject_df)

    summary_meta = mock_attempts_df.attrs.get("summary_report_meta")
    if isinstance(summary_meta, dict):
        unatt_sec = summary_meta.get("unattempted_time_sec")
        unatt_cnt = summary_meta.get("unattempted_count")
        if unatt_sec and unatt_sec >= 900:
            mins = int(unatt_sec // 60)
            secs = int(unatt_sec % 60)
            cnt_txt = f"{unatt_cnt} unattempted questions" if unatt_cnt else "unattempted questions"
            rules.insert(
                0,
                f"Time Leak Alert: You spent {mins}m {secs:02d}s on {cnt_txt}. Cutting skip-decision time in half frees ~{mins // 2} minutes for reviewing flagged MCQs.",
            )
        over_budget = summary_meta.get("over_budget_subjects") or []
        if over_budget:
            rules.append(
                "Pacing Over-Budget: " + ", ".join(over_budget) + " exceeded target subject time."
            )

    return {
        "mock_id": int(summary_row["mock_id"]),
        "actual_marks": round(actual_marks, 2),
        "potential_marks": round(potential_marks, 2),
        "recoverable_marks_clf": round(clf_recoverable, 2),
        "recoverable_marks_reg": reg_recoverable,
        "predicted_gate_score_actual": round(float(np.clip(350.0 + actual_marks * 7.2, 0, 1000)), 1),
        "predicted_gate_score_potential": round(
            float(np.clip(350.0 + potential_marks * 7.2, 0, 1000)), 1
        ),
        "wrong_count": int(len(wrong_df)),
        "predicted_silly_count": int(len(silly_df)),
        "trigger_breakdown": trigger_df,
        "subject_breakdown": subject_df,
        "flagged_questions": flagged_questions,
        "action_rules": rules,
    }
