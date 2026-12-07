"""Realistic GATE CS 65-question mock-test data simulator."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from gate_diagnostics.constants import Q_TYPE_SPECS, TRAP_TYPES
from gate_diagnostics.features import aggregate_mock_summary

# 65-question official GATE pattern: 10 GA (15M) + 55 Core/Math (85M) = 100M
_SUBJECT_BLUEPRINT: list[tuple[str, str, int]] = [
    ("GA", "MCQ_1M", 5),
    ("GA", "MCQ_2M", 5),
    ("EnggMath", "MCQ_1M", 2),
    ("EnggMath", "NAT_1M", 2),
    ("EnggMath", "MCQ_2M", 2),
    ("EnggMath", "NAT_2M", 2),
    ("DS_Prog", "MCQ_1M", 2),
    ("DS_Prog", "NAT_1M", 1),
    ("DS_Prog", "MCQ_2M", 2),
    ("DS_Prog", "MSQ_2M", 1),
    ("Algo", "MCQ_1M", 2),
    ("Algo", "MCQ_2M", 2),
    ("Algo", "NAT_2M", 2),
    ("OS", "MCQ_1M", 2),
    ("OS", "NAT_1M", 1),
    ("OS", "MCQ_2M", 2),
    ("OS", "MSQ_2M", 1),
    ("DBMS", "MCQ_1M", 2),
    ("DBMS", "NAT_1M", 1),
    ("DBMS", "MCQ_2M", 2),
    ("DBMS", "NAT_2M", 1),
    ("CN", "MCQ_1M", 2),
    ("CN", "MCQ_2M", 2),
    ("CN", "NAT_2M", 1),
    ("TOC", "MCQ_1M", 2),
    ("TOC", "MCQ_2M", 2),
    ("TOC", "MSQ_2M", 1),
    ("CD", "MCQ_1M", 1),
    ("CD", "NAT_1M", 1),
    ("CD", "MCQ_2M", 2),
    ("COA", "MCQ_1M", 1),
    ("COA", "NAT_1M", 1),
    ("COA", "MCQ_2M", 2),
    ("COA", "NAT_2M", 1),
    ("Digital", "MCQ_1M", 1),
    ("Digital", "NAT_1M", 1),
    ("Digital", "MCQ_2M", 1),
    ("Digital", "NAT_2M", 1),
]

_BASE_MASTERY: dict[str, float] = {
    "GA": 0.80,
    "EnggMath": 0.68,
    "DS_Prog": 0.78,
    "Algo": 0.72,
    "OS": 0.66,
    "DBMS": 0.74,
    "CN": 0.62,
    "TOC": 0.64,
    "CD": 0.52,
    "COA": 0.48,
    "Digital": 0.65,
}


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def generate_synthetic_gate_data(
    n_mocks: int = 60,
    seed: int = 42,
    inject_missing_rate: float = 0.015,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic question-level and summary-level GATE mock test DataFrames."""
    rng = np.random.default_rng(seed)

    question_template: list[tuple[str, str]] = []
    for subj, q_type, count in _SUBJECT_BLUEPRINT:
        question_template.extend([(subj, q_type)] * count)

    assert len(question_template) == 65, f"Expected 65 questions, got {len(question_template)}"

    records: list[dict[str, object]] = []
    rolling_acc_state = dict(_BASE_MASTERY)

    for mock_id in range(1, n_mocks + 1):
        # Student steadily improves over the preparation timeline
        progress_boost = (mock_id - 1) / max(1, n_mocks - 1) * 0.14
        # Some mocks are sharp/focused days; others are fatigued/rushed days
        mock_rush_tendency = rng.uniform(0.05, 0.85)
        mock_difficulty_shift = rng.normal(0.0, 0.06)

        order = rng.permutation(len(question_template))
        current_minute = 2.0

        for idx_pos, q_idx in enumerate(order):
            subj, q_type = question_template[q_idx]
            spec = Q_TYPE_SPECS[q_type]
            max_marks = spec["max_marks"]
            neg_penalty = spec["neg_penalty"]
            exp_time = spec["expected_time_sec"]

            difficulty = rng.choice(["Easy", "Medium", "Hard"], p=[0.30, 0.46, 0.24])
            diff_penalty = {"Easy": 0.12, "Medium": 0.0, "Hard": -0.22}[difficulty]

            topic_acc = float(
                np.clip(
                    rolling_acc_state[subj] + progress_boost + rng.normal(0, 0.05),
                    0.25,
                    0.95,
                )
            )

            # Decide attempt vs skip
            attempt_prob = np.clip(
                0.72 + 0.35 * (topic_acc - 0.5) + diff_penalty + mock_difficulty_shift,
                0.30,
                0.98,
            )
            attempted = int(rng.random() < attempt_prob)

            # Late exam rush compresses time spent near minute 150-180
            progress_in_exam = idx_pos / len(order)
            test_minute = float(np.clip(current_minute + rng.uniform(0.5, 4.2), 1.0, 180.0))
            in_rush = test_minute >= 150.0

            if attempted == 0:
                time_spent = float(np.clip(rng.normal(35.0, 15.0), 8.0, 110.0))
                current_minute = min(180.0, test_minute + time_spent / 60.0 * 0.6)
                records.append(
                    {
                        "mock_id": mock_id,
                        "question_num": int(q_idx + 1),
                        "subject": subj,
                        "q_type": q_type,
                        "difficulty": difficulty,
                        "attempted": 0,
                        "is_correct": 0,
                        "marks_awarded": 0.0,
                        "max_marks": max_marks,
                        "neg_penalty": neg_penalty,
                        "time_spent_sec": round(time_spent, 1),
                        "test_minute": round(test_minute, 1),
                        "answer_changes": 0,
                        "revisit_count": int(rng.random() < 0.15),
                        "rolling_topic_acc": round(topic_acc, 3),
                        "trap_type": "None",
                        "is_execution_error": 0,
                    }
                )
                continue

            # Trap assignment (more common on Easy/Medium wordy or NAT questions)
            if q_type.startswith("NAT") and rng.random() < 0.24:
                trap_type = rng.choice(["NAT_Rounding", "Unit_Conversion", "Sign_Error"])
            elif rng.random() < 0.18:
                trap_type = rng.choice(["Negation_NOT_EXCEPT", "Option_Order_Confusion"])
            else:
                trap_type = "None"

            # Time spent distribution (fatigued mocks rush more often)
            speed_factor = rng.lognormal(mean=-0.05 - 0.35 * (mock_rush_tendency - 0.45), sigma=0.38)
            if in_rush and rng.random() < mock_rush_tendency:
                speed_factor *= rng.uniform(0.25, 0.50)
            time_spent = float(np.clip(exp_time * speed_factor, 15.0, 360.0))
            current_minute = min(180.0, test_minute + time_spent / 60.0 * 0.75)

            revisit_count = int(rng.poisson(0.55 if not in_rush else 0.35))
            switch_prob = 0.06 + 0.22 * mock_rush_tendency + 0.12 * (revisit_count > 0) + 0.10 * in_rush
            answer_changes = int(rng.random() < switch_prob)
            if answer_changes and rng.random() < 0.25:
                answer_changes += 1

            # True conceptual correctness probability
            p_concept_ok = _sigmoid(
                3.2 * (topic_acc - 0.55)
                + {"Easy": 1.35, "Medium": 0.20, "Hard": -1.15}[difficulty]
                + mock_difficulty_shift * 2.5
                - (0.25 if q_type == "MSQ_2M" else 0.0)
            )
            concept_ok = rng.random() < p_concept_ok

            # Execution error probability *given* the student actually knew the concept
            exec_error_logit = (
                -3.05
                + 1.65 * (1.0 if in_rush else 0.0)
                + 1.65 * (1.0 if time_spent < 0.48 * exp_time else 0.0)
                + 1.50 * min(answer_changes, 2)
                + 1.45 * (1.0 if trap_type != "None" else 0.0)
                + 0.45 * min(revisit_count, 2)
                + 0.40 * (topic_acc - 0.65)
                + 0.85 * (mock_rush_tendency - 0.45)
            )
            p_exec_error_if_known = _sigmoid(exec_error_logit)

            if concept_ok:
                if rng.random() < p_exec_error_if_known:
                    is_correct = 0
                    is_execution_error = 1
                else:
                    is_correct = 1
                    is_execution_error = 0
            else:
                is_correct = 0
                # Small realistic label noise (~4%)
                is_execution_error = int(rng.random() < 0.04)

            if is_correct == 1:
                marks_awarded = max_marks
            else:
                marks_awarded = -neg_penalty

            records.append(
                {
                    "mock_id": mock_id,
                    "question_num": int(q_idx + 1),
                    "subject": subj,
                    "q_type": q_type,
                    "difficulty": difficulty,
                    "attempted": 1,
                    "is_correct": is_correct,
                    "marks_awarded": round(marks_awarded, 4),
                    "max_marks": max_marks,
                    "neg_penalty": neg_penalty,
                    "time_spent_sec": round(time_spent, 1),
                    "test_minute": round(test_minute, 1),
                    "answer_changes": answer_changes,
                    "revisit_count": revisit_count,
                    "rolling_topic_acc": round(topic_acc, 3),
                    "trap_type": trap_type if trap_type in TRAP_TYPES else "None",
                    "is_execution_error": is_execution_error,
                }
            )

    attempts_df = pd.DataFrame(records)

    # Inject light missingness in non-key numeric features to exercise SimpleImputer
    if inject_missing_rate > 0:
        for col in ["time_spent_sec", "rolling_topic_acc"]:
            mask = rng.random(len(attempts_df)) < inject_missing_rate
            attempts_df.loc[mask, col] = np.nan

    summaries_df = aggregate_mock_summary(attempts_df)
    return attempts_df, summaries_df


def save_synthetic_dataset(
    output_dir: Path,
    n_mocks: int = 60,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate and persist question_attempts.csv and mock_summaries.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    attempts_df, summaries_df = generate_synthetic_gate_data(n_mocks=n_mocks, seed=seed)
    attempts_path = output_dir / "question_attempts.csv"
    summaries_path = output_dir / "mock_summaries.csv"
    attempts_df.to_csv(attempts_path, index=False)
    summaries_df.to_csv(summaries_path, index=False)
    return attempts_path, summaries_path


if __name__ == "__main__":
    raw_dir = Path(__file__).resolve().parents[2] / "data" / "raw"
    a_path, s_path = save_synthetic_dataset(raw_dir)
    print(f"Saved {a_path} and {s_path}")
