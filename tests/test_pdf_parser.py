"""Tests for CSV/PDF mock-test parsing and schema normalization."""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gate_diagnostics.data_generator import generate_synthetic_gate_data
from gate_diagnostics.diagnostics import diagnose_mock_test
from gate_diagnostics.pdf_parser import (
    build_sample_mock_pdf,
    load_uploaded_mock_file,
    normalize_attempts_dataframe,
)
from gate_diagnostics.train import train_and_evaluate


def test_tabular_pdf_roundtrip_and_diagnostics(tmp_path: Path) -> None:
    attempts_df, _ = generate_synthetic_gate_data(n_mocks=2, seed=21)
    one_mock = attempts_df[attempts_df["mock_id"] == 1].copy()

    pdf_bytes = build_sample_mock_pdf(one_mock)
    parsed_df, inferred = load_uploaded_mock_file("mock_01.pdf", pdf_bytes)

    assert len(parsed_df) == 65
    assert "mock_id" in parsed_df.columns
    assert parsed_df["question_num"].nunique() == 65
    assert isinstance(inferred, list)

    train_and_evaluate(tmp_path, n_mocks=30, seed=42)
    clf = joblib.load(tmp_path / "models" / "execution_risk_classifier.joblib")
    reg = joblib.load(tmp_path / "models" / "recoverable_marks_regressor.joblib")

    diag = diagnose_mock_test(parsed_df, clf, reg)
    assert diag["wrong_count"] >= 0
    assert diag["potential_marks"] >= diag["actual_marks"]


def test_response_sheet_style_text_pdf() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    lines = [
        "Q.1",
        "Subject : OS",
        "Question Type : MCQ",
        "Status : Answered",
        "Chosen Option : A",
        "Correct Option : B",
        "Marks : -0.67",
        "Time : 38s",
        "Q.2",
        "Subject : Algo",
        "Question Type : NAT",
        "Status : Answered",
        "Marks : 2.0",
        "Time : 140s",
        "Q.3",
        "Subject : DBMS",
        "Question Type : MCQ",
        "Status : Not Answered",
        "Marks : 0",
    ]
    for line in lines:
        pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")

    parsed_df, _ = load_uploaded_mock_file("response_sheet.pdf", bytes(pdf.output()))
    assert len(parsed_df) == 3
    assert parsed_df.loc[0, "q_type"] == "MCQ_2M"
    assert parsed_df.loc[0, "is_correct"] == 0
    assert parsed_df.loc[1, "is_correct"] == 1
    assert parsed_df.loc[2, "attempted"] == 0


def test_csv_alias_normalization() -> None:
    raw = pd.DataFrame(
        {
            "Q#": [1, 2],
            "Topic": ["Operating Systems", "Algorithms"],
            "Type": ["MCQ", "NAT"],
            "Marks": [-0.33, 2.0],
        }
    )
    norm_df, inferred = normalize_attempts_dataframe(raw)
    assert norm_df.loc[0, "subject"] == "OS"
    assert norm_df.loc[1, "subject"] == "Algo"
    assert norm_df.loc[0, "is_correct"] == 0
    assert norm_df.loc[1, "is_correct"] == 1
    assert len(inferred) > 0


def test_invalid_pdf_raises_helpful_error() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, "Random document without mock test data")
    with pytest.raises(ValueError, match="Could not detect"):
        load_uploaded_mock_file("invalid.pdf", bytes(pdf.output()))


def test_examgoal_summary_report_pdf_exact_score(tmp_path: Path) -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_font("Helvetica", size=10)
    page1_lines = [
        "ExamGOAL PYQ TEST REPORT",
        "GATE CSE 2016 Set 1",
        "Your score",
        "55.67/100",
        "+58 for correct answers",
        "-2.33 negative marking",
        "Attempted",
        "48/65",
        "17 not attempted",
        "On wrong 30:04 16.7%",
        "On not attempted 37:19 20.7%",
        "Subject-wise performance",
        "SUBJECT SCORE ATTEMPTED ACCURACY TIME",
        "Theory of Computation",
        "5/9 6/6 66.7% 18:22/16:12",
        "Operating Systems",
        "7/9 4/5 100% 22:27/16:12",
        "Algorithms",
        "4/10 5/6 60% 10:05/18:00",
        "Digital Logic",
        "3.33/7 4/5 75% 8:36/12:36",
        "Database Management System 5/5 4/4 100% 8:48/9:00",
        "Data Structures",
        "2.67/6 3/4 66.7% 10:17/10:48",
        "Computer Networks",
        "2.67/10 5/6 40% 15:09/18:00",
    ]
    page2_lines = [
        "SUBJECT SCORE ATTEMPTED ACCURACY TIME",
        "Compiler Design",
        "4/5 3/3 66.7% 6:40/9:00",
        "General Aptitude",
        "10/15 6/10 100% 18:30/27:00",
        "Discrete Mathematics",
        "4/13 3/9 100% 7:04/23:24",
        "Programming Languages",
        "3/6 2/4 100% 5:28/10:48",
        "Computer Organization",
        "5/5 3/3 100% 5:32/9:00",
        "Question types",
        "Single correct MCQ 31.67/58 28/39 82.1% 1:07:27/1:44:24",
        "Numerical 24/42 20/26 75% 1:09:31/1:15:36",
    ]

    pdf.add_page()
    for line in page1_lines:
        pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
    pdf.add_page()
    for line in page2_lines:
        pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")

    parsed_df, notes = load_uploaded_mock_file("ExamGOAL_GATE_2016.pdf", bytes(pdf.output()))
    assert len(parsed_df) == 65
    assert round(float(parsed_df["marks_awarded"].sum()), 2) == 55.67
    assert any("55.67/100" in n for n in notes)

    train_and_evaluate(tmp_path, n_mocks=30, seed=42)
    clf = joblib.load(tmp_path / "models" / "execution_risk_classifier.joblib")
    reg = joblib.load(tmp_path / "models" / "recoverable_marks_regressor.joblib")
    diag = diagnose_mock_test(parsed_df, clf, reg)

    assert diag["actual_marks"] == 55.67
    assert diag["wrong_count"] == 10
    assert "pace_pct" in diag["flagged_questions"].columns
    assert any("Time Leak Alert" in r for r in diag["action_rules"])
    assert any("Attempt Coverage Opportunity" in r for r in diag["action_rules"])

    overview = diag["subject_overview"]
    assert len(overview) == 12
    math_row = overview[overview["subject"] == "DM"].iloc[0]
    ga_row = overview[overview["subject"] == "GA"].iloc[0]
    ds_row = overview[overview["subject"] == "DS"].iloc[0]
    assert math_row["skipped_marks_left"] == 9.0
    assert ga_row["skipped_marks_left"] == 5.0
    assert ds_row["skipped_marks_left"] == 2.0
    assert math_row["recommendation"] == "Increase Attempt Coverage"


def test_examgoal_table_and_split_lines_pdf() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=9)
    pdf.cell(0, 6, "ExamGOAL PYQ TEST REPORT - Score 55.67/100 (-2.33 negative marking)", new_x="LMARGIN", new_y="NEXT")

    # Simulate bordered table like ExamGOAL where columns extract via pdfplumber.extract_tables()
    rows = [
        ["SUBJECT", "SCORE", "ATTEMPTED", "ACCURACY", "TIME"],
        ["Theory of Computation", "5/9", "6/6", "66.7%", "18:22/16:12"],
        ["Operating Systems", "7/9", "4/5", "100%", "22:27/16:12"],
        ["Algorithms", "4/10", "5/6", "60%", "10:05/18:00"],
        ["Digital Logic", "3.33/7", "4/5", "75%", "8:36/12:36"],
        ["Database Management System", "5/5", "4/4", "100%", "8:48/9:00"],
        ["Data Structures", "2.67/6", "3/4", "66.7%", "10:17/10:48"],
        ["Computer Networks", "2.67/10", "5/6", "40%", "15:09/18:00"],
        ["Compiler Design", "4/5", "3/3", "66.7%", "6:40/9:00"],
        ["General Aptitude", "10/15", "6/10", "100%", "18:30/27:00"],
        ["Discrete Mathematics", "4/13", "3/9", "100%", "7:04/23:24"],
        ["Programming Languages", "3/6", "2/4", "100%", "5:28/10:48"],
        ["Computer Organization", "5/5", "3/3", "100%", "5:32/9:00"],
    ]
    widths = [58, 22, 26, 24, 34]
    for r in rows:
        for val, w in zip(r, widths):
            pdf.cell(w, 6, val, border=1)
        pdf.ln()

    parsed_df, _ = load_uploaded_mock_file("examgoal_table.pdf", bytes(pdf.output()))
    assert len(parsed_df) == 65
    assert round(float(parsed_df["marks_awarded"].sum()), 2) == 55.67


def test_examgoal_offset_score_above_subject_pdf() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=9)
    lines = [
        "ExamGOAL PYQ TEST REPORT 55.67/100 -2.33 negative marking",
        "5/9",
        "Theory of Computation 6/6 66.7% 18:22/16:12",
        "7/9",
        "Operating Systems 4/5 100% 22:27/16:12",
        "3.33/7",
        "Digital Logic 4/5 75% 8:36/12:36",
    ]
    for ln in lines:
        pdf.cell(0, 6, ln, new_x="LMARGIN", new_y="NEXT")

    parsed_df, _ = load_uploaded_mock_file("examgoal_offset.pdf", bytes(pdf.output()))
    assert len(parsed_df) == 16
    assert round(float(parsed_df["marks_awarded"].sum()), 2) == 15.33


def test_kerning_gap_and_shortcut_subject_names() -> None:
    raw = pd.DataFrame(
        {
            "Q#": [1, 2, 3, 4],
            "Subject": [
                "Theory of Computatio n",
                "Data Structure",
                "Operating System s",
                "Database Management Syste m",
            ],
            "Type": ["MCQ", "MCQ", "NAT", "MCQ"],
            "Marks": [-0.33, 2.0, 2.0, 1.0],
        }
    )
    norm_df, _ = normalize_attempts_dataframe(raw)
    assert norm_df["subject"].tolist() == ["TOC", "DS", "OS", "DBMS"]



