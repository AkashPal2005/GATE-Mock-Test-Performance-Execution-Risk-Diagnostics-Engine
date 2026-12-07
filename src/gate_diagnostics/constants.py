"""Domain constants and shared schemas for the GATE Diagnostics Engine."""

from __future__ import annotations

SUBJECTS: list[str] = [
    "GA",
    "EnggMath",
    "DS_Prog",
    "Algo",
    "OS",
    "DBMS",
    "CN",
    "TOC",
    "CD",
    "COA",
    "Digital",
]

Q_TYPE_SPECS: dict[str, dict[str, float]] = {
    "MCQ_1M": {"max_marks": 1.0, "neg_penalty": 1.0 / 3.0, "expected_time_sec": 75.0},
    "MCQ_2M": {"max_marks": 2.0, "neg_penalty": 2.0 / 3.0, "expected_time_sec": 150.0},
    "MSQ_2M": {"max_marks": 2.0, "neg_penalty": 0.0, "expected_time_sec": 165.0},
    "NAT_1M": {"max_marks": 1.0, "neg_penalty": 0.0, "expected_time_sec": 95.0},
    "NAT_2M": {"max_marks": 2.0, "neg_penalty": 0.0, "expected_time_sec": 175.0},
}

DIFFICULTIES: list[str] = ["Easy", "Medium", "Hard"]

TRAP_TYPES: list[str] = [
    "None",
    "Negation_NOT_EXCEPT",
    "Unit_Conversion",
    "NAT_Rounding",
    "Sign_Error",
    "Option_Order_Confusion",
]

CLF_NUMERIC_FEATURES: list[str] = [
    "time_spent_sec",
    "test_minute",
    "answer_changes",
    "revisit_count",
    "rolling_topic_acc",
    "time_ratio",
    "rush_zone_flag",
    "confidence_mismatch",
    "has_trap_flag",
    "max_marks",
]

CLF_CATEGORICAL_FEATURES: list[str] = [
    "subject",
    "q_type",
    "difficulty",
    "trap_type",
]

REG_NUMERIC_FEATURES: list[str] = [
    "wrong_count",
    "mcq_accuracy",
    "negative_marks_lost",
    "easy_wrong_marks",
    "hard_wrong_marks",
    "late_rush_wrong_marks",
    "answer_switch_wrong_marks",
    "trap_wrong_marks",
    "fast_wrong_marks",
    "any_signal_wrong_marks",
    "avg_rolling_topic_acc",
]
