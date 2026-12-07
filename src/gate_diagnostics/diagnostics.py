"""Post-mock Diagnostics Engine combining classification probabilities and regression forecasts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gate_diagnostics.constants import (
    CLF_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES,
    MISTAKE_REASON_MAP,
    REG_NUMERIC_FEATURES,
)
from gate_diagnostics.features import aggregate_mock_summary, engineer_question_features


def apply_mistake_tags(
    mock_attempts_df: pd.DataFrame,
    overrides: dict[int, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Apply user-tagged mistake reasons and behavioral edits to a mock DataFrame."""
    out = mock_attempts_df.copy()
    out.attrs = dict(mock_attempts_df.attrs)
    if "user_mistake_reason" not in out.columns:
        out["user_mistake_reason"] = "Auto (ML Estimate)"
    if not overrides:
        return out

    for q_num, fields in overrides.items():
        mask = out["question_num"] == int(q_num)
        if not mask.any():
            continue
        reason = str(fields.get("mistake_reason", "Auto (ML Estimate)"))
        out.loc[mask, "user_mistake_reason"] = reason
        spec = MISTAKE_REASON_MAP.get(reason, {})

        if "difficulty" in fields and fields["difficulty"]:
            out.loc[mask, "difficulty"] = str(fields["difficulty"])
        elif "difficulty" in spec:
            out.loc[mask, "difficulty"] = str(spec["difficulty"])

        if "time_spent_sec" in fields and pd.notna(fields["time_spent_sec"]):
            out.loc[mask, "time_spent_sec"] = float(fields["time_spent_sec"])
        elif "time_spent_sec" in spec:
            out.loc[mask, "time_spent_sec"] = np.minimum(
                out.loc[mask, "time_spent_sec"].astype(float),
                float(spec["time_spent_sec"]),
            )

        if "answer_changes" in fields and pd.notna(fields["answer_changes"]):
            out.loc[mask, "answer_changes"] = int(fields["answer_changes"])
        if "answer_changes" in spec:
            out.loc[mask, "answer_changes"] = np.maximum(
                out.loc[mask, "answer_changes"].astype(int),
                int(spec["answer_changes"]),
            )

        if "trap_type" in spec:
            out.loc[mask, "trap_type"] = str(spec["trap_type"])
        if "test_minute" in spec:
            out.loc[mask, "test_minute"] = float(spec["test_minute"])

    return out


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
        elif "Unit" in trigger_name or "Decimal" in trigger_name or "Rounding" in trigger_name:
            rules.append(
                f"Unit / Decimal Check ({marks:.2f} marks lost): Before typing any NAT value, re-read whether the answer asks for %, ratio/decimal, or specific units."
            )
        elif "Wrong Option" in trigger_name or "Switching" in trigger_name:
            rules.append(
                f"Option-Verification Rule ({marks:.2f} marks lost): Match your derived value/statement to each option label (A/B/C/D) before clicking Save & Next."
            )
        elif "Trap" in trigger_name or "Misread" in trigger_name or "Calculation" in trigger_name:
            rules.append(
                f"Trap-Check Rule ({marks:.2f} marks lost): Underline NOT/EXCEPT keywords and double-check signs/units before saving answers."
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
                f"{top_subj['subject']} is an execution leak ({top_subj['execution_marks_lost']:.2f} execution marks lost vs {top_subj['conceptual_marks_lost']:.2f} conceptual) — slow down rather than re-reading theory."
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
    """Run full execution-risk and score-recovery diagnostics on one mock test."""
    df = engineer_question_features(mock_attempts_df)
    summary_df = aggregate_mock_summary(df)
    if summary_df.empty:
        raise ValueError("Input mock DataFrame is empty.")
    summary_row = summary_df.iloc[0]

    wrong_mask = (df["attempted"] == 1) & (df["is_correct"] == 0)
    wrong_df = df[wrong_mask].copy()

    if len(wrong_df) > 0:
        wrong_df["pace_pct"] = np.round(wrong_df["time_ratio"] * 100.0, 1)
        clf_cols = CLF_NUMERIC_FEATURES + CLF_CATEGORICAL_FEATURES
        probs = classifier_pipeline.predict_proba(wrong_df[clf_cols])[:, 1]
        wrong_df["execution_risk_prob"] = np.round(probs, 3)
        wrong_df["predicted_execution_error"] = (probs >= threshold).astype(int)
        wrong_df["primary_trigger"] = wrong_df.apply(_primary_trigger, axis=1)

        if "user_mistake_reason" in wrong_df.columns:
            for idx, row in wrong_df.iterrows():
                reason = str(row.get("user_mistake_reason") or "Auto (ML Estimate)")
                spec = MISTAKE_REASON_MAP.get(reason, {})
                if "is_execution_error" in spec:
                    wrong_df.at[idx, "predicted_execution_error"] = int(spec["is_execution_error"])
                if "trigger" in spec:
                    wrong_df.at[idx, "primary_trigger"] = str(spec["trigger"])
        else:
            wrong_df["user_mistake_reason"] = "Auto (ML Estimate)"
    else:
        wrong_df["pace_pct"] = pd.Series(dtype=float)
        wrong_df["execution_risk_prob"] = pd.Series(dtype=float)
        wrong_df["predicted_execution_error"] = pd.Series(dtype=int)
        wrong_df["primary_trigger"] = pd.Series(dtype=str)
        wrong_df["user_mistake_reason"] = pd.Series(dtype=str)

    exec_err_df = wrong_df[wrong_df["predicted_execution_error"] == 1]
    actual_marks = float(summary_row["actual_marks"])
    clf_recoverable = float(exec_err_df["marks_lost_opportunity"].sum())
    potential_marks = min(100.0, actual_marks + clf_recoverable)

    reg_recoverable: float | None = None
    if regressor_pipeline is not None:
        reg_pred = float(regressor_pipeline.predict(summary_df[REG_NUMERIC_FEATURES])[0])
        reg_recoverable = max(0.0, round(reg_pred, 2))

    # Trigger breakdown (overall + by subject)
    if len(exec_err_df) > 0:
        trigger_df = (
            exec_err_df.groupby("primary_trigger", as_index=False)
            .agg(
                count=("question_num", "count"),
                marks_lost=("marks_lost_opportunity", "sum"),
            )
            .rename(columns={"primary_trigger": "trigger"})
            .sort_values("marks_lost", ascending=False)
            .reset_index(drop=True)
        )
        trigger_df["marks_lost"] = trigger_df["marks_lost"].round(2)

        trigger_subject_df = (
            exec_err_df.groupby(["primary_trigger", "subject"], as_index=False)
            .agg(
                count=("question_num", "count"),
                marks_lost=("marks_lost_opportunity", "sum"),
            )
            .rename(columns={"primary_trigger": "trigger"})
        )
        trigger_subject_df["marks_lost"] = trigger_subject_df["marks_lost"].round(2)

        subj_summary_map: dict[str, str] = {}
        for trig_name, grp in trigger_subject_df.groupby("trigger"):
            ordered = grp.sort_values("marks_lost", ascending=False)
            subj_summary_map[str(trig_name)] = ", ".join(
                f"{r['subject']}: {r['marks_lost']:.2f} marks" for _, r in ordered.iterrows()
            )
        trigger_df["subjects"] = trigger_df["trigger"].map(subj_summary_map).fillna("")
    else:
        trigger_df = pd.DataFrame(columns=["trigger", "subjects", "count", "marks_lost"])
        trigger_subject_df = pd.DataFrame(columns=["trigger", "subject", "count", "marks_lost"])

    # Subject-level Execution vs Concept matrix
    subj_rows: list[dict[str, Any]] = []
    for subj, grp in wrong_df.groupby("subject"):
        exec_lost = float(
            grp.loc[grp["predicted_execution_error"] == 1, "marks_lost_opportunity"].sum()
        )
        c_lost = float(
            grp.loc[grp["predicted_execution_error"] == 0, "marks_lost_opportunity"].sum()
        )
        rec = "Execution Discipline" if exec_lost > c_lost else "Concept Revision"
        subj_rows.append(
            {
                "subject": subj,
                "wrong_count": int(len(grp)),
                "execution_error_count": int((grp["predicted_execution_error"] == 1).sum()),
                "conceptual_count": int((grp["predicted_execution_error"] == 0).sum()),
                "execution_marks_lost": round(exec_lost, 2),
                "conceptual_marks_lost": round(c_lost, 2),
                "recommendation": rec,
            }
        )
    subject_df = pd.DataFrame(subj_rows)
    if not subject_df.empty:
        subject_df = subject_df.sort_values(
            ["execution_marks_lost", "conceptual_marks_lost"], ascending=False
        ).reset_index(drop=True)

    flagged_cols = [
        "question_num",
        "subject",
        "q_type",
        "difficulty",
        "time_spent_sec",
        "pace_pct",
        "test_minute",
        "answer_changes",
        "trap_type",
        "marks_lost_opportunity",
        "execution_risk_prob",
        "predicted_execution_error",
        "user_mistake_reason",
        "primary_trigger",
    ]
    flagged_questions = (
        wrong_df[flagged_cols]
        .sort_values(
            ["predicted_execution_error", "execution_risk_prob", "marks_lost_opportunity"],
            ascending=False,
        )
        .reset_index(drop=True)
    )

    rules = _generate_action_rules(trigger_df, subject_df)

    summary_meta = mock_attempts_df.attrs.get("summary_report_meta")
    is_summary_report = isinstance(summary_meta, dict)
    subject_stats_meta = summary_meta.get("subject_stats", {}) if is_summary_report else {}

    # Full per-subject overview (Accuracy %, Time vs Budget, Skipped Marks Left, Execution vs Concept)
    overview_rows: list[dict[str, Any]] = []
    wrong_by_subj = {s: g for s, g in wrong_df.groupby("subject")}
    for subj, grp in df.groupby("subject"):
        att_grp = grp[grp["attempted"] == 1]
        unatt_grp = grp[grp["attempted"] == 0]
        w_grp = wrong_by_subj.get(subj)

        exec_lost = (
            float(w_grp.loc[w_grp["predicted_execution_error"] == 1, "marks_lost_opportunity"].sum())
            if w_grp is not None
            else 0.0
        )
        c_lost = (
            float(w_grp.loc[w_grp["predicted_execution_error"] == 0, "marks_lost_opportunity"].sum())
            if w_grp is not None
            else 0.0
        )
        wrong_cnt = int(len(w_grp)) if w_grp is not None else 0

        if subj in subject_stats_meta:
            st_meta = subject_stats_meta[subj]
            att_cnt = int(st_meta["attempted"])
            tot_cnt = int(st_meta["total_qs"])
            acc_pct = round(100.0 * st_meta["correct"] / max(1, att_cnt), 1)
            spent_min = int(round(st_meta["time_spent_sec"] / 60.0))
            budget_min = int(round(st_meta["time_budget_sec"] / 60.0))
            time_str = f"{spent_min}m / {budget_min}m"
            skipped_marks = round(float(st_meta["skipped_marks_left"]), 2)
        else:
            att_cnt = int(len(att_grp))
            tot_cnt = int(len(grp))
            acc_pct = round(100.0 * float(att_grp["is_correct"].mean()), 1) if att_cnt > 0 else 0.0
            spent_min = int(round(float(grp["time_spent_sec"].sum()) / 60.0))
            time_str = f"{spent_min}m"
            skipped_marks = round(float(unatt_grp["max_marks"].sum()), 2)

        if wrong_cnt == 0 and skipped_marks >= 4.0 and acc_pct >= 85.0:
            focus = "Increase Attempt Coverage"
        elif wrong_cnt > 0 and exec_lost > c_lost:
            focus = "Execution Discipline"
        elif c_lost > 0:
            focus = "Concept Revision"
        elif skipped_marks >= 4.0:
            focus = "Attempt Coverage"
        else:
            focus = "Strong"

        overview_rows.append(
            {
                "subject": subj,
                "attempted_str": f"{att_cnt}/{tot_cnt}",
                "accuracy_pct": acc_pct,
                "time_vs_budget": time_str,
                "wrong_count": wrong_cnt,
                "execution_marks_lost": round(exec_lost, 2),
                "conceptual_marks_lost": round(c_lost, 2),
                "skipped_marks_left": skipped_marks,
                "recommendation": focus,
            }
        )

    subject_overview = pd.DataFrame(overview_rows)
    if not subject_overview.empty:
        subject_overview = subject_overview.sort_values(
            ["skipped_marks_left", "execution_marks_lost", "conceptual_marks_lost"],
            ascending=False,
        ).reset_index(drop=True)

        cov_opps = subject_overview[
            (subject_overview["accuracy_pct"] >= 85.0)
            & (subject_overview["skipped_marks_left"] >= 4.0)
        ]
        if not cov_opps.empty:
            top_cov = cov_opps.iloc[0]
            rules.append(
                f"Attempt Coverage Opportunity: In {top_cov['subject']} ({top_cov['accuracy_pct']:.0f}% accuracy, {top_cov['time_vs_budget']}), you left {top_cov['skipped_marks_left']:.1f} marks unattempted — aim for 2-3 more attempts next mock."
            )

    if is_summary_report:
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
        "predicted_execution_error_count": int(len(exec_err_df)),
        "trigger_breakdown": trigger_df,
        "trigger_subject_breakdown": trigger_subject_df,
        "subject_breakdown": subject_df,
        "subject_overview": subject_overview,
        "flagged_questions": flagged_questions,
        "action_rules": rules,
        "is_summary_report": is_summary_report,
    }
