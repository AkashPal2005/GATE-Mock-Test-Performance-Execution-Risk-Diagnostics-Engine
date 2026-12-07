"""CSV and PDF mock-test parser and schema normalizer for GATE Diagnostics."""

from __future__ import annotations

import io
import re
from typing import Iterable

import numpy as np
import pandas as pd
import pdfplumber

from gate_diagnostics.constants import DIFFICULTIES, Q_TYPE_SPECS, SUBJECTS, TRAP_TYPES

_COLUMN_ALIASES: dict[str, str] = {
    "q": "question_num",
    "q#": "question_num",
    "q_no": "question_num",
    "qno": "question_num",
    "question": "question_num",
    "question_no": "question_num",
    "question_id": "question_num",
    "qid": "question_num",
    "subj": "subject",
    "topic": "subject",
    "section": "subject",
    "type": "q_type",
    "qtype": "q_type",
    "question_type": "q_type",
    "diff": "difficulty",
    "level": "difficulty",
    "marks": "marks_awarded",
    "score": "marks_awarded",
    "marks_scored": "marks_awarded",
    "time": "time_spent_sec",
    "time_sec": "time_spent_sec",
    "time_taken": "time_spent_sec",
    "duration": "time_spent_sec",
    "minute": "test_minute",
    "exam_minute": "test_minute",
    "switches": "answer_changes",
    "option_changes": "answer_changes",
    "revisits": "revisit_count",
    "topic_acc": "rolling_topic_acc",
    "topic_accuracy": "rolling_topic_acc",
    "trap": "trap_type",
    "correct": "is_correct",
    "is_right": "is_correct",
}

_KNOWN_SUBJECT_MAP: dict[str, str] = {s.lower(): s for s in SUBJECTS}
_KNOWN_SUBJECT_MAP.update(
    {
        "general aptitude": "GA",
        "aptitude": "GA",
        "math": "EnggMath",
        "mathematics": "EnggMath",
        "engineering mathematics": "EnggMath",
        "discrete math": "DM",
        "discrete mathematics": "DM",
        "dm": "DM",
        "ds": "DS",
        "data structure": "DS",
        "data structures": "DS",
        "programming": "PL",
        "programming language": "PL",
        "programming languages": "PL",
        "c programming": "PL",
        "pl": "PL",
        "algorithm": "Algo",
        "algorithms": "Algo",
        "operating system": "OS",
        "operating systems": "OS",
        "databases": "DBMS",
        "database management system": "DBMS",
        "database management systems": "DBMS",
        "computer network": "CN",
        "computer networks": "CN",
        "networks": "CN",
        "theory of computation": "TOC",
        "compiler design": "CD",
        "compilers": "CD",
        "computer organization": "COA",
        "computer organization and architecture": "COA",
        "digital logic": "Digital",
    }
)
_COMPACT_SUBJECT_MAP: dict[str, str] = {
    re.sub(r"[^a-z0-9]+", "", k): v for k, v in _KNOWN_SUBJECT_MAP.items()
}


def _canonical_q_type(raw_val: object, marks_hint: float | None = None) -> str:
    text = str(raw_val or "").strip().upper().replace(" ", "_")
    if text in Q_TYPE_SPECS:
        return text
    if "MSQ" in text:
        return "MSQ_2M"
    if "NAT" in text:
        if "1" in text or (marks_hint is not None and abs(marks_hint) <= 1.05 and marks_hint != 0):
            return "NAT_1M"
        return "NAT_2M"
    if "MCQ" in text or text == "":
        if "2" in text or (marks_hint is not None and (abs(marks_hint) > 1.05 or abs(marks_hint + 0.67) < 0.1)):
            return "MCQ_2M"
        return "MCQ_1M"
    return "MCQ_1M"


def _canonical_subject(raw_val: object) -> str:
    text = re.sub(r"\s+", " ", str(raw_val or "")).strip()
    if not text:
        return "GA"
    key = text.lower()
    if key in _KNOWN_SUBJECT_MAP:
        return _KNOWN_SUBJECT_MAP[key]
    compact = re.sub(r"[^a-z0-9]+", "", key)
    if compact in _COMPACT_SUBJECT_MAP:
        return _COMPACT_SUBJECT_MAP[compact]
    for alias_compact, target in _COMPACT_SUBJECT_MAP.items():
        if len(alias_compact) >= 4 and alias_compact in compact:
            return target
    return text


def normalize_attempts_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Normalize uploaded CSV/PDF tables into the full diagnostics schema."""
    if raw_df.empty:
        raise ValueError("Uploaded file contains 0 rows.")

    df = raw_df.copy()
    renamed: dict[str, str] = {}
    for col in df.columns:
        clean = re.sub(r"[^a-z0-9_#]+", "_", str(col).strip().lower()).strip("_")
        renamed[col] = _COLUMN_ALIASES.get(clean, clean)
    df = df.rename(columns=renamed)
    df = df.loc[:, ~df.columns.duplicated()]

    inferred: list[str] = []

    if "mock_id" not in df.columns:
        df["mock_id"] = 1
        inferred.append("mock_id (set to 1)")
    df["mock_id"] = pd.to_numeric(df["mock_id"], errors="coerce").fillna(1).astype(int)

    if "question_num" not in df.columns:
        df["question_num"] = np.arange(1, len(df) + 1)
        inferred.append("question_num (sequential)")
    else:
        df["question_num"] = (
            pd.to_numeric(df["question_num"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
            .fillna(pd.Series(np.arange(1, len(df) + 1), index=df.index))
            .astype(int)
        )

    if "subject" not in df.columns:
        df["subject"] = "GA"
        inferred.append("subject (defaulted)")
    else:
        df["subject"] = df["subject"].apply(_canonical_subject)

    marks_series = (
        pd.to_numeric(df["marks_awarded"], errors="coerce")
        if "marks_awarded" in df.columns
        else pd.Series(np.nan, index=df.index)
    )

    if "q_type" not in df.columns:
        df["q_type"] = [
            _canonical_q_type("MCQ", m if pd.notna(m) else None) for m in marks_series
        ]
        inferred.append("q_type (inferred from marks)")
    else:
        df["q_type"] = [
            _canonical_q_type(qt, m if pd.notna(m) else None)
            for qt, m in zip(df["q_type"], marks_series)
        ]

    df["max_marks"] = df["q_type"].map(lambda qt: Q_TYPE_SPECS[qt]["max_marks"])
    df["neg_penalty"] = df["q_type"].map(lambda qt: Q_TYPE_SPECS[qt]["neg_penalty"])

    if "difficulty" not in df.columns:
        df["difficulty"] = "Medium"
        inferred.append("difficulty (Medium)")
    else:
        df["difficulty"] = (
            df["difficulty"]
            .astype(str)
            .str.strip()
            .str.title()
            .where(lambda s: s.isin(DIFFICULTIES), "Medium")
        )

    # Resolve attempted, is_correct, marks_awarded consistently
    if "is_correct" in df.columns:
        df["is_correct"] = (
            df["is_correct"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"1", "true", "yes", "correct", "right", "pass"})
            .astype(int)
        )
    elif marks_series.notna().any():
        df["is_correct"] = (marks_series.fillna(0.0) > 0).astype(int)
        inferred.append("is_correct (from marks_awarded)")
    else:
        df["is_correct"] = 0
        inferred.append("is_correct (defaulted to 0)")

    if "attempted" in df.columns:
        df["attempted"] = (
            df["attempted"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"1", "true", "yes", "answered", "attempted"})
            .astype(int)
        )
    elif "status" in df.columns:
        df["attempted"] = (
            ~df["status"].astype(str).str.lower().str.contains("not answered|unattempted|skip")
        ).astype(int)
        inferred.append("attempted (from status)")
    elif marks_series.notna().any():
        df["attempted"] = ((marks_series.fillna(0.0) != 0) | (df["is_correct"] == 1)).astype(int)
        inferred.append("attempted (from marks_awarded)")
    else:
        df["attempted"] = 1
        inferred.append("attempted (defaulted to 1)")

    if "marks_awarded" not in df.columns or marks_series.isna().all():
        df["marks_awarded"] = np.where(
            df["attempted"] == 0,
            0.0,
            np.where(df["is_correct"] == 1, df["max_marks"], -df["neg_penalty"]),
        )
        inferred.append("marks_awarded (from GATE marking rule)")
    else:
        df["marks_awarded"] = marks_series.fillna(0.0).astype(float)

    if "time_spent_sec" not in df.columns:
        df["time_spent_sec"] = df["q_type"].map(
            lambda qt: Q_TYPE_SPECS[qt]["expected_time_sec"] * 0.85
        )
        inferred.append("time_spent_sec (estimated)")
    else:
        df["time_spent_sec"] = (
            pd.to_numeric(
                df["time_spent_sec"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0],
                errors="coerce",
            )
            .fillna(90.0)
            .astype(float)
        )

    if "test_minute" not in df.columns:
        df["test_minute"] = np.round(np.linspace(3.0, 177.0, len(df)), 1)
        inferred.append("test_minute (paced 3-177 min)")
    else:
        df["test_minute"] = pd.to_numeric(df["test_minute"], errors="coerce").fillna(90.0)

    for col, default in (("answer_changes", 0), ("revisit_count", 0)):
        if col not in df.columns:
            df[col] = default
            inferred.append(f"{col} ({default})")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default).astype(int)

    if "rolling_topic_acc" not in df.columns:
        df["rolling_topic_acc"] = 0.65
        inferred.append("rolling_topic_acc (0.65)")
    else:
        df["rolling_topic_acc"] = (
            pd.to_numeric(df["rolling_topic_acc"], errors="coerce").fillna(0.65).astype(float)
        )

    if "trap_type" not in df.columns:
        df["trap_type"] = "None"
        inferred.append("trap_type (None)")
    else:
        df["trap_type"] = (
            df["trap_type"]
            .astype(str)
            .str.strip()
            .where(lambda s: s.isin(TRAP_TYPES), "None")
        )

    return df, inferred


def _extract_tables_from_pdf(pdf: pdfplumber.PDF) -> pd.DataFrame | None:
    collected_rows: list[list[str]] = []
    header: list[str] | None = None

    for page in pdf.pages:
        for table in page.extract_tables() or []:
            cleaned_rows = [
                [str(cell or "").replace("\n", " ").strip() for cell in row]
                for row in table
                if row and any(str(cell or "").strip() for cell in row)
            ]
            if not cleaned_rows:
                continue

            if header is None:
                if len(cleaned_rows) < 2:
                    continue
                candidate_header = [c.lower() for c in cleaned_rows[0]]
                header_text = " ".join(candidate_header)
                # Skip summary tables (e.g. ExamGOAL SUBJECT/TYPE | SCORE | ATTEMPTED | ACCURACY | TIME)
                if "attempted" in header_text and "accuracy" in header_text:
                    continue
                looks_like_mock_table = any(
                    token in header_text
                    for token in ("question", "q#", "q_no", "subject", "q_type", "marks", "correct")
                )
                if not looks_like_mock_table:
                    continue
                header = cleaned_rows[0]
                collected_rows.extend(cleaned_rows[1:])
            elif len(cleaned_rows[0]) == len(header):
                if [c.lower() for c in cleaned_rows[0]] == [h.lower() for h in header]:
                    collected_rows.extend(cleaned_rows[1:])
                else:
                    collected_rows.extend(cleaned_rows)

    if header and collected_rows:
        return pd.DataFrame(collected_rows, columns=header)
    return None


def _parse_text_blocks_from_pdf(full_text: str) -> pd.DataFrame:
    """Parse GATE response-sheet style text blocks or structured line items."""
    # Strategy 1: GATE Response Sheet blocks ("Q.1" ... "Question Type : MCQ" ... "Status : Answered")
    block_splits = re.split(r"(?m)^\s*(?:Q\.?\s*|Question\s+)(\d+)\b", full_text)
    records: list[dict[str, object]] = []

    if len(block_splits) >= 5:
        for i in range(1, len(block_splits) - 1, 2):
            q_num = int(block_splits[i])
            body = block_splits[i + 1]

            qt_match = re.search(r"Question\s*Type\s*:\s*(MCQ|MSQ|NAT)", body, re.IGNORECASE)
            status_match = re.search(
                r"Status\s*:\s*(Answered|Not\s*Answered|Marked\s*For\s*Review)",
                body,
                re.IGNORECASE,
            )
            chosen_match = re.search(r"Chosen\s*(?:Option|Answer)\s*:\s*([^\n\r]+)", body, re.IGNORECASE)
            correct_match = re.search(r"Correct\s*(?:Option|Answer)\s*:\s*([^\n\r]+)", body, re.IGNORECASE)
            marks_match = re.search(r"Marks(?:\s*Awarded)?\s*:\s*([+-]?\d+(?:\.\d+)?)", body, re.IGNORECASE)
            subj_match = re.search(r"(?:Subject|Section)\s*:\s*([A-Za-z0-9_ &/-]+)", body, re.IGNORECASE)
            time_match = re.search(r"Time(?:\s*Spent)?\s*:\s*(\d+(?:\.\d+)?)\s*s?", body, re.IGNORECASE)

            if not any((qt_match, status_match, marks_match, chosen_match)):
                continue

            status_txt = status_match.group(1).lower() if status_match else "answered"
            attempted = 0 if "not" in status_txt else 1

            marks_val = float(marks_match.group(1)) if marks_match else np.nan
            if pd.notna(marks_val):
                is_correct = 1 if marks_val > 0 else 0
            elif chosen_match and correct_match:
                is_correct = int(
                    chosen_match.group(1).strip().lower() == correct_match.group(1).strip().lower()
                )
            else:
                is_correct = 0

            records.append(
                {
                    "question_num": q_num,
                    "subject": subj_match.group(1).strip() if subj_match else "GA",
                    "q_type": qt_match.group(1).upper() if qt_match else "MCQ",
                    "attempted": attempted,
                    "is_correct": is_correct,
                    "marks_awarded": marks_val,
                    "time_spent_sec": float(time_match.group(1)) if time_match else np.nan,
                }
            )

    if records:
        return pd.DataFrame(records)

    # Strategy 2: Compact line-per-question summaries (e.g. "1 OS MCQ_1M Easy Wrong -0.33 42s 155m")
    line_pattern = re.compile(
        r"^\s*Q?(\d{1,2})\s+([A-Za-z_]+)\s+(MCQ_1M|MCQ_2M|MSQ_2M|NAT_1M|NAT_2M|MCQ|MSQ|NAT)\s+"
        r"(Easy|Medium|Hard)\s+(Correct|Wrong|Skipped|Unattempted)\s+([+-]?\d+(?:\.\d+)?)"
        r"(?:\s+(\d+(?:\.\d+)?)s?)?(?:\s+(\d+(?:\.\d+)?)m?)?",
        re.IGNORECASE,
    )
    for line in full_text.splitlines():
        m = line_pattern.match(line.strip())
        if not m:
            continue
        status_word = m.group(5).lower()
        records.append(
            {
                "question_num": int(m.group(1)),
                "subject": m.group(2),
                "q_type": m.group(3),
                "difficulty": m.group(4),
                "attempted": 0 if status_word in {"skipped", "unattempted"} else 1,
                "is_correct": 1 if status_word == "correct" else 0,
                "marks_awarded": float(m.group(6)),
                "time_spent_sec": float(m.group(7)) if m.group(7) else np.nan,
                "test_minute": float(m.group(8)) if m.group(8) else np.nan,
            }
        )

    if records:
        return pd.DataFrame(records)

    raise ValueError(
        "Could not detect a question table or GATE response-sheet format in the uploaded PDF. "
        "Download the Sample PDF from the sidebar to see the supported layout, or upload a CSV."
    )


def _parse_mmss_to_sec(clock_str: str) -> float:
    parts = [int(p) for p in clock_str.strip().split(":")]
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    return 0.0


def _extract_summary_table_lines(pdf: pdfplumber.PDF) -> list[str]:
    """Extract space-joined rows from any ExamGOAL-style summary tables across pages."""
    summary_lines: list[str] = []
    strategies = [
        None,
        {"vertical_strategy": "text", "horizontal_strategy": "lines"},
    ]
    for page in pdf.pages:
        for settings in strategies:
            tables = (
                page.extract_tables(table_settings=settings)
                if settings is not None
                else page.extract_tables()
            )
            for table in tables or []:
                for row in table:
                    if not row:
                        continue
                    cells = [str(cell or "").replace("\n", " ").strip() for cell in row]
                    non_empty = [c for c in cells if c]
                    if len(non_empty) >= 4:
                        summary_lines.append(" ".join(non_empty))
    return summary_lines


def _extract_subject_label_before(prefix_text: str) -> str:
    """Clean trailing header/footer tokens before a matched summary metrics row."""
    cleaned = re.sub(
        r".*?(?:Subject-wise performance|SUBJECT\s+SCORE\s+ATTEMPTED\s+ACCURACY\s+TIME|TYPE\s+SCORE\s+ATTEMPTED\s+ACCURACY\s+TIME|Keep practising.*?Google Play)",
        "",
        prefix_text,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned


def _try_parse_summary_report_pdf(
    full_text: str,
    extra_table_lines: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]] | None:
    """Parse ExamGOAL / subject-wise GATE summary report PDFs into question-level rows."""
    row_re = re.compile(
        r"([+-]?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s+"
        r"(\d+)\s*/\s*(\d+)\s+"
        r"(\d+(?:\.\d+)?)%\s+"
        r"((?:\d+:)?\d+:\d+)\s*/\s*((?:\d+:)?\d+:\d+)"
    )

    qtype_labels = {"single correct mcq", "numerical", "msq", "multiple select", "nat", "mcq"}
    subject_rows: list[dict[str, object]] = []
    seen_subjects: set[str] = set()

    def _add_match(label: str, m: re.Match[str]) -> None:
        clean_label = label.strip(" :-|")
        low = clean_label.lower()
        if (
            not clean_label
            or low in qtype_labels
            or "subject" in low
            or "single correct" in low
            or "numerical" in low
            or low in seen_subjects
        ):
            return
        seen_subjects.add(low)

        score_got = float(m.group(1))
        score_max = float(m.group(2))
        attempted = int(m.group(3))
        total_qs = int(m.group(4))
        acc_pct = float(m.group(5))
        time_spent_sec = _parse_mmss_to_sec(m.group(6))
        time_budget_sec = _parse_mmss_to_sec(m.group(7))

        correct = min(attempted, int(round(attempted * acc_pct / 100.0)))
        wrong = max(0, attempted - correct)
        unattempted = max(0, total_qs - attempted)

        subject_rows.append(
            {
                "raw_subject": clean_label,
                "subject": _canonical_subject(clean_label),
                "score_got": score_got,
                "score_max": score_max,
                "attempted": attempted,
                "total_qs": total_qs,
                "acc": acc_pct / 100.0,
                "correct": correct,
                "wrong": wrong,
                "unattempted": unattempted,
                "time_spent_sec": time_spent_sec,
                "time_budget_sec": time_budget_sec,
                "min_neg_thirds": (round((-score_got) * 3) % 3) if wrong > 0 else 0,
            }
        )

    # Pass 1: table rows extracted by pdfplumber + line-by-line text
    candidate_lines = list(extra_table_lines or []) + [
        ln.strip() for ln in full_text.splitlines() if ln.strip()
    ]
    for idx, line in enumerate(candidate_lines):
        m = row_re.search(line)
        if not m:
            continue
        label = line[: m.start()].strip()
        if not label and idx > 0:
            label = candidate_lines[idx - 1].strip()
        _add_match(label, m)

    # Pass 2: flattened whitespace fallback (handles cells/progress-bars split across lines)
    if len(subject_rows) < 2:
        flat_text = re.sub(r"\s+", " ", full_text)
        last_end = 0
        for m in row_re.finditer(flat_text):
            prefix = flat_text[last_end : m.start()]
            label = _extract_subject_label_before(prefix)
            _add_match(label, m)
            last_end = m.end()

    # Pass 3: score/max placed slightly higher than Subject + attempted/total + acc% + time
    if len(subject_rows) < 2:
        flat_text = re.sub(r"\s+", " ", full_text)
        split_re = re.compile(
            r"([+-]?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s+"
            r"([A-Za-z][A-Za-z &/\-]{2,45}?)\s+"
            r"(\d+)\s*/\s*(\d+)\s+"
            r"(\d+(?:\.\d+)?)%\s+"
            r"((?:\d+:)?\d+:\d+)\s*/\s*((?:\d+:)?\d+:\d+)"
        )
        for sm in split_re.finditer(flat_text):
            reordered = (
                f"{sm.group(1)}/{sm.group(2)} {sm.group(4)}/{sm.group(5)} "
                f"{sm.group(6)}% {sm.group(7)}/{sm.group(8)}"
            )
            rm = row_re.match(reordered)
            if rm:
                _add_match(sm.group(3), rm)

    if len(subject_rows) < 2:
        return None

    # Match total negative marking if reported (e.g. "−2.33 negative marking")
    neg_match = re.search(r"[\u2212\-]\s*(\d+(?:\.\d+)?)\s+negative\s+marking", full_text, re.IGNORECASE)
    score_match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*/\s*100\b", full_text)
    unatt_time_match = re.search(r"On\s+not\s+attempted\s+((?:\d+:)?\d+:\d+)", full_text, re.IGNORECASE)
    unatt_count_match = re.search(r"(\d+)\s+not\s+attempted", full_text, re.IGNORECASE)

    for row in subject_rows:
        row["neg_thirds"] = int(row["min_neg_thirds"])

    if neg_match:
        target_neg_thirds = round(float(neg_match.group(1)) * 3)
        current_thirds = sum(int(r["neg_thirds"]) for r in subject_rows)
        # Distribute remaining multiples of 3 thirds to subjects with wrong capacity
        wrong_subjects = sorted(
            [r for r in subject_rows if int(r["wrong"]) > 0],
            key=lambda r: (int(r["wrong"]), -float(r["acc"])),
            reverse=True,
        )
        while current_thirds + 3 <= target_neg_thirds and wrong_subjects:
            progressed = False
            for r in wrong_subjects:
                if int(r["neg_thirds"]) + 3 <= 2 * int(r["wrong"]):
                    r["neg_thirds"] = int(r["neg_thirds"]) + 3
                    current_thirds += 3
                    progressed = True
                    if current_thirds + 3 > target_neg_thirds:
                        break
            if not progressed:
                break

    # Reconstruct exact question-level rows preserving subject score & total score
    records: list[dict[str, object]] = []
    q_counter = 1
    total_attempted_all = sum(int(r["attempted"]) for r in subject_rows) or 1
    cumulative_minute = 4.0

    for row in subject_rows:
        subj = str(row["subject"])
        correct = int(row["correct"])
        wrong = int(row["wrong"])
        unattempted = int(row["unattempted"])
        neg_thirds = int(row["neg_thirds"])
        positive_marks = int(round(float(row["score_got"]) + neg_thirds / 3.0))

        # Partition positive_marks across `correct` questions (1M and 2M)
        n_2m_correct = max(0, min(correct, positive_marks - correct)) if correct > 0 else 0
        n_1m_correct = max(0, correct - n_2m_correct)

        # Partition neg_thirds across `wrong` questions into MCQ_2M (2), MCQ_1M (1), NAT (0)
        rem_thirds = neg_thirds
        n_2m_wrong_mcq = 0
        n_1m_wrong_mcq = 0
        while rem_thirds >= 2 and (n_2m_wrong_mcq + n_1m_wrong_mcq) < wrong:
            # Prefer 2M MCQ if remaining thirds is 2 or leaves feasible count
            n_2m_wrong_mcq += 1
            rem_thirds -= 2
        while rem_thirds >= 1 and (n_2m_wrong_mcq + n_1m_wrong_mcq) < wrong:
            n_1m_wrong_mcq += 1
            rem_thirds -= 1
        n_wrong_nat = max(0, wrong - n_2m_wrong_mcq - n_1m_wrong_mcq)

        attempted_q = max(1, int(row["attempted"]))
        avg_q_time = float(row["time_spent_sec"]) / attempted_q
        budget_q_time = float(row["time_budget_sec"]) / max(1, int(row["total_qs"]))
        pace_ratio = float(avg_q_time / max(1.0, budget_q_time))

        def _append_q(q_type: str, attempted_flag: int, is_correct_flag: int, marks_val: float, q_time: float) -> None:
            nonlocal q_counter, cumulative_minute
            test_min = min(179.0, cumulative_minute)
            if attempted_flag == 1:
                cumulative_minute = min(179.0, cumulative_minute + max(1.2, q_time / 60.0))
            records.append(
                {
                    "mock_id": 1,
                    "question_num": q_counter,
                    "subject": subj,
                    "q_type": q_type,
                    "difficulty": "Medium",
                    "attempted": attempted_flag,
                    "is_correct": is_correct_flag,
                    "marks_awarded": round(marks_val, 4),
                    "time_spent_sec": round(q_time, 1),
                    "test_minute": round(test_min, 1),
                    "answer_changes": 0,
                    "revisit_count": 0,
                    "rolling_topic_acc": round(float(row["acc"]), 3),
                    "trap_type": "None",
                }
            )
            q_counter += 1

        for _ in range(n_2m_correct):
            _append_q("MCQ_2M", 1, 1, 2.0, avg_q_time)
        for _ in range(n_1m_correct):
            _append_q("MCQ_1M", 1, 1, 1.0, avg_q_time)
        for _ in range(n_2m_wrong_mcq):
            _append_q("MCQ_2M", 1, 0, -2.0 / 3.0, avg_q_time * min(1.0, pace_ratio))
        for _ in range(n_1m_wrong_mcq):
            _append_q("MCQ_1M", 1, 0, -1.0 / 3.0, avg_q_time * min(1.0, pace_ratio))
        for _ in range(n_wrong_nat):
            _append_q("NAT_2M", 1, 0, 0.0, avg_q_time * min(1.0, pace_ratio))
        for _ in range(unattempted):
            _append_q("MCQ_1M", 0, 0, 0.0, 35.0)

    df, _ = normalize_attempts_dataframe(pd.DataFrame(records))

    # Aggregate per-canonical-subject stats (e.g. Data Structures + Programming -> DS_Prog)
    subject_stats: dict[str, dict[str, float]] = {}
    for r in subject_rows:
        canon = str(r["subject"])
        entry = subject_stats.setdefault(
            canon,
            {
                "score_got": 0.0,
                "score_max": 0.0,
                "attempted": 0.0,
                "total_qs": 0.0,
                "correct": 0.0,
                "wrong": 0.0,
                "time_spent_sec": 0.0,
                "time_budget_sec": 0.0,
                "skipped_marks_left": 0.0,
            },
        )
        pos_marks = round(float(r["score_got"]) + float(r["neg_thirds"]) / 3.0)
        # Reconstruct exact wrong max marks used above
        rem_t = int(r["neg_thirds"])
        w_rem = int(r["wrong"])
        w_max = 0.0
        while rem_t >= 2 and w_rem > 0:
            w_max += 2.0
            rem_t -= 2
            w_rem -= 1
        while rem_t >= 1 and w_rem > 0:
            w_max += 1.0
            rem_t -= 1
            w_rem -= 1
        w_max += w_rem * 2.0
        skipped_m = max(0.0, float(r["score_max"]) - pos_marks - w_max)

        entry["score_got"] += float(r["score_got"])
        entry["score_max"] += float(r["score_max"])
        entry["attempted"] += float(r["attempted"])
        entry["total_qs"] += float(r["total_qs"])
        entry["correct"] += float(r["correct"])
        entry["wrong"] += float(r["wrong"])
        entry["time_spent_sec"] += float(r["time_spent_sec"])
        entry["time_budget_sec"] += float(r["time_budget_sec"])
        entry["skipped_marks_left"] += skipped_m

    over_budget = [
        f"{r['subject']} ({int(r['time_spent_sec']//60)}m vs {int(r['time_budget_sec']//60)}m budget)"
        for r in subject_rows
        if float(r["time_spent_sec"]) > float(r["time_budget_sec"]) * 1.15
    ]
    df.attrs["summary_report_meta"] = {
        "source": "ExamGOAL / Subject Summary PDF",
        "reported_score": float(score_match.group(1)) if score_match else round(float(df["marks_awarded"].sum()), 2),
        "unattempted_time_sec": _parse_mmss_to_sec(unatt_time_match.group(1)) if unatt_time_match else None,
        "unattempted_count": int(unatt_count_match.group(1)) if unatt_count_match else None,
        "over_budget_subjects": over_budget,
        "subject_stats": subject_stats,
    }

    reported_txt = f"{df.attrs['summary_report_meta']['reported_score']:.2f}/100"
    inferred_notes = [
        f"Summary report mode (exact score {reported_txt} across {len(subject_rows)} subjects; question-level timestamps & option switches are not included in summary PDFs)"
    ]
    return df, inferred_notes


def parse_mock_pdf(file_bytes: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Extract question-level mock data from a tabular, summary-report, or response-sheet PDF."""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        table_df = _extract_tables_from_pdf(pdf)
        if table_df is not None:
            return normalize_attempts_dataframe(table_df)

        summary_table_lines = _extract_summary_table_lines(pdf)

        page_texts: list[str] = []
        layout_texts: list[str] = []
        for page in pdf.pages:
            txt = page.extract_text() or ""
            if txt.strip():
                page_texts.append(txt)
            ltxt = page.extract_text(layout=True) or ""
            if ltxt.strip():
                layout_texts.append(ltxt)

    if not page_texts and not summary_table_lines:
        raise ValueError(
            "This PDF contains no extractable text (it appears to be a scanned image). "
            "Please export a text-based PDF or upload a CSV file."
        )

    combined_text = "\n".join(page_texts)
    layout_combined = "\n".join(layout_texts)

    summary_result = _try_parse_summary_report_pdf(
        layout_combined or combined_text, extra_table_lines=summary_table_lines
    )
    if summary_result is None and layout_combined and layout_combined != combined_text:
        summary_result = _try_parse_summary_report_pdf(
            combined_text, extra_table_lines=summary_table_lines
        )
    if summary_result is not None:
        return summary_result

    parsed_df = _parse_text_blocks_from_pdf(combined_text)
    return normalize_attempts_dataframe(parsed_df)


def load_uploaded_mock_file(filename: str, file_bytes: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Load and normalize an uploaded .csv or .pdf mock test file."""
    lower_name = filename.lower()
    if lower_name.endswith(".csv"):
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
        return normalize_attempts_dataframe(raw_df)
    if lower_name.endswith(".pdf"):
        return parse_mock_pdf(file_bytes)
    raise ValueError("Unsupported file type. Please upload a .csv or .pdf file.")


def build_sample_mock_pdf(mock_df: pd.DataFrame) -> bytes:
    """Generate a clean tabular PDF sample from one mock DataFrame using fpdf2."""
    from fpdf import FPDF

    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    mock_id = int(mock_df["mock_id"].iloc[0]) if "mock_id" in mock_df.columns else 1
    pdf.cell(0, 8, f"GATE Mock Test #{mock_id} - Attempt Log", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    cols: list[tuple[str, int]] = [
        ("question_num", 23),
        ("subject", 24),
        ("q_type", 22),
        ("difficulty", 22),
        ("attempted", 20),
        ("is_correct", 20),
        ("marks_awarded", 25),
        ("time_spent_sec", 26),
        ("test_minute", 23),
        ("answer_changes", 25),
        ("trap_type", 42),
    ]

    pdf.set_font("Helvetica", "B", 7)
    for col_name, width in cols:
        pdf.cell(width, 7, col_name, border=1, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 7.5)
    for _, row in mock_df.iterrows():
        for col_name, width in cols:
            val = row.get(col_name, "")
            txt = "" if pd.isna(val) else str(val)
            pdf.cell(width, 6, txt[:22], border=1, align="C")
        pdf.ln()

    return bytes(pdf.output())
