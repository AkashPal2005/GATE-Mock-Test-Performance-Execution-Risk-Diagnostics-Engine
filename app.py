"""Streamlit dashboard for GATE Mock Test Performance & Execution-Risk Diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gate_diagnostics.constants import (
    CLF_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES,
    DIFFICULTIES,
    MISTAKE_REASON_OPTIONS,
)
from gate_diagnostics.diagnostics import apply_mistake_tags, diagnose_mock_test
from gate_diagnostics.features import engineer_question_features
from gate_diagnostics.pdf_parser import build_sample_mock_pdf, load_uploaded_mock_file
from gate_diagnostics.train import train_and_evaluate

st.set_page_config(
    page_title="GATE Mock Test & Execution-Risk Diagnostics",
    page_icon=":material/analytics:",
    layout="wide",
)


@st.cache_resource
def load_models() -> tuple[object, object, dict]:
    models_dir = ROOT / "models"
    clf_path = models_dir / "execution_risk_classifier.joblib"
    reg_path = models_dir / "recoverable_marks_regressor.joblib"
    report_path = models_dir / "metrics_report.json"

    if not clf_path.exists() or not reg_path.exists() or not report_path.exists():
        train_and_evaluate(ROOT)

    clf = joblib.load(clf_path)
    reg = joblib.load(reg_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return clf, reg, report


@st.cache_data
def load_default_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir = ROOT / "data" / "raw"
    attempts_path = raw_dir / "question_attempts.csv"
    summaries_path = raw_dir / "mock_summaries.csv"
    if not attempts_path.exists() or not summaries_path.exists():
        train_and_evaluate(ROOT)
    return pd.read_csv(attempts_path), pd.read_csv(summaries_path)


clf_pipe, reg_pipe, metrics_report = load_models()
default_attempts_df, default_summaries_df = load_default_data()
if "mistake_overrides" not in st.session_state:
    st.session_state["mistake_overrides"] = {}
if "prob_threshold" not in st.session_state:
    st.session_state["prob_threshold"] = 0.50
if "last_upload_sig" not in st.session_state:
    st.session_state["last_upload_sig"] = None

# Sidebar controls
with st.sidebar:
    st.header("Mock test controls", anchor=False)
    uploaded_file = st.file_uploader(
        "Upload mock attempt log (CSV or PDF)",
        type=["csv", "pdf"],
        help="Upload a CSV or text-based PDF (table export or GATE response-sheet format).",
    )

    inferred_columns: list[str] = []
    if uploaded_file is not None:
        try:
            active_attempts_df, inferred_columns = load_uploaded_mock_file(
                uploaded_file.name, uploaded_file.getvalue()
            )
            st.success(
                f"Loaded {len(active_attempts_df)} rows from {uploaded_file.name}.",
                icon=":material/check_circle:",
            )
            if inferred_columns:
                st.caption("Defaulted/inferred fields: " + ", ".join(inferred_columns[:6]))
        except ValueError as exc:
            st.error(str(exc), title="Could not parse uploaded file")
            active_attempts_df = default_attempts_df
    else:
        active_attempts_df = default_attempts_df

    is_summary_upload = isinstance(active_attempts_df.attrs.get("summary_report_meta"), dict)
    current_upload_sig = (
        f"{uploaded_file.name}:{len(active_attempts_df)}" if uploaded_file is not None else "default"
    )
    if st.session_state["last_upload_sig"] != current_upload_sig:
        st.session_state["last_upload_sig"] = current_upload_sig
        st.session_state["prob_threshold"] = 0.25 if is_summary_upload else 0.50

    available_mocks = sorted(active_attempts_df["mock_id"].unique().tolist())
    selected_mock_id = st.selectbox(
        "Select mock test ID",
        options=available_mocks,
        index=len(available_mocks) - 1,
    )

    prob_threshold = st.slider(
        "Execution risk probability threshold",
        min_value=0.15,
        max_value=0.80,
        step=0.05,
        key="prob_threshold",
        help="Lower threshold catches more execution errors (higher recall); higher threshold is stricter (higher precision).",
    )
    if is_summary_upload:
        st.caption(
            "Summary PDF mode: threshold auto-set to 0.25 because ExamGOAL reports omit question timestamps and option switches."
        )

    with st.popover("Sample CSV / PDF formats", icon=":material/download:", width="stretch"):
        sample_mock = default_attempts_df[
            default_attempts_df["mock_id"] == default_attempts_df["mock_id"].max()
        ].copy()
        st.download_button(
            "Download sample CSV",
            data=sample_mock.to_csv(index=False).encode("utf-8"),
            file_name="sample_gate_mock.csv",
            mime="text/csv",
            width="stretch",
        )
        st.download_button(
            "Download sample PDF",
            data=build_sample_mock_pdf(sample_mock),
            file_name="sample_gate_mock.pdf",
            mime="application/pdf",
            width="stretch",
        )

    if st.button("Retrain models on raw data", icon=":material/refresh:", width="stretch"):
        load_models.clear()
        load_default_data.clear()
        train_and_evaluate(ROOT)
        st.rerun()

# Title & navigation
st.title("GATE mock test & execution-risk diagnostics", anchor=False)
st.caption(
    "Separates preventable execution errors from conceptual gaps using Logistic Regression and Ridge/ElasticNet pipelines."
)

view = st.segmented_control(
    "Dashboard section",
    options=["Mock autopsy", "Progress & fatigue", "Model insights"],
    default="Mock autopsy",
    required=True,
    label_visibility="collapsed",
)

if view == "Mock autopsy":
    upload_sig = uploaded_file.name if uploaded_file is not None else "default"
    mock_edit_key = f"{upload_sig}_{selected_mock_id}"
    saved_overrides = st.session_state["mistake_overrides"].get(mock_edit_key, {})

    mock_df = active_attempts_df[active_attempts_df["mock_id"] == selected_mock_id].copy()
    mock_df.attrs = dict(active_attempts_df.attrs)
    mock_df = apply_mistake_tags(mock_df, saved_overrides)
    diag = diagnose_mock_test(
        mock_df,
        classifier_pipeline=clf_pipe,
        regressor_pipeline=reg_pipe,
        threshold=prob_threshold,
    )

    # KPI Row
    with st.container(horizontal=True):
        st.metric(
            "Actual marks",
            f"{diag['actual_marks']:.2f} / 100",
            f"GATE ~{diag['predicted_gate_score_actual']:.0f}",
            border=True,
            chart_data=default_summaries_df["actual_marks"].tail(12).tolist(),
            chart_type="line",
        )
        st.metric(
            "Conceptual potential",
            f"{diag['potential_marks']:.2f} / 100",
            f"+{diag['recoverable_marks_clf']:.2f} recoverable",
            border=True,
            chart_data=default_summaries_df["potential_marks"].tail(12).tolist(),
            chart_type="line",
        )
        st.metric(
            "Flagged execution risks",
            f"{diag['predicted_execution_error_count']} / {diag['wrong_count']} wrong",
            f"GATE ~{diag['predicted_gate_score_potential']:.0f} potential",
            border=True,
        )
        reg_val = (
            f"{diag['recoverable_marks_reg']:.2f} marks"
            if diag["recoverable_marks_reg"] is not None
            else "N/A"
        )
        st.metric(
            "Ridge recoverable estimate",
            reg_val,
            "Test-level regression check",
            border=True,
        )

    # Action rules card
    with st.container(border=True):
        st.subheader("Next-mock action checklist", anchor=False)
        for rule in diag["action_rules"]:
            st.info(rule, icon=":material/tips_and_updates:")

    # Charts row
    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.subheader("Execution risk triggers (marks lost)", anchor=False)
            trig_df = diag["trigger_breakdown"]
            if not trig_df.empty:
                short_map = {
                    "End-of-Test Rush (150-180 min)": "Late Rush (150m+)",
                    "Impulsive Speeding (<50% exp. time)": "Fast / Rushed",
                    "Second-Guessing / Calculation Slip": "Calculation / Slip",
                    "Answer Switching": "Option Switch",
                    "Unit / % vs Decimal Slip": "% vs Decimal",
                    "Marked Wrong Option (Known Answer)": "Wrong Option",
                    "Misread Keyword (NOT/EXCEPT)": "Misread Keyword",
                    "Calculation / Sign Slip": "Sign / Calc Slip",
                }
                ts_df = diag["trigger_subject_breakdown"].copy()
                ts_df["short_trigger"] = ts_df["trigger"].map(
                    lambda t: short_map.get(str(t), str(t)[:18])
                )
                ts_agg = ts_df.groupby(["short_trigger", "subject"], as_index=False)[
                    "marks_lost"
                ].sum()
                wide_trig = (
                    ts_agg.pivot(index="short_trigger", columns="subject", values="marks_lost")
                    .fillna(0.0)
                    .round(2)
                )
                ordered_short = [
                    short_map.get(str(t), str(t)[:18])
                    for t in trig_df["trigger"].tolist()
                ]
                ordered_short = [s for i, s in enumerate(ordered_short) if s in wide_trig.index and s not in ordered_short[:i]]
                wide_trig = wide_trig.reindex(ordered_short).reset_index()
                subj_cols = [c for c in wide_trig.columns if c != "short_trigger"]

                st.echarts_chart(
                    {
                        "legend": {"top": 0, "left": "center"},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": wide_trig},
                        "xAxis": {
                            "type": "category",
                            "axisLabel": {"interval": 0, "rotate": 15, "margin": 10},
                        },
                        "yAxis": {
                            "type": "value",
                            "name": "Marks lost",
                            "nameLocation": "middle",
                            "nameGap": 38,
                        },
                        "grid": {"containLabel": True, "left": 48, "right": 16, "top": 52, "bottom": 12},
                        "series": [
                            {
                                "type": "bar",
                                "name": subj_name,
                                "stack": "trigger_loss",
                                "barMaxWidth": 48,
                                "encode": {"x": "short_trigger", "y": subj_name},
                            }
                            for subj_name in subj_cols
                        ],
                    },
                    height=300,
                    alt="Stacked vertical bar chart showing marks lost per execution risk trigger broken down by subject",
                )
                st.dataframe(
                    trig_df[["trigger", "subjects", "count", "marks_lost"]],
                    hide_index=True,
                    column_config={
                        "trigger": "Mistake trigger",
                        "subjects": "Subject breakdown",
                        "count": "Questions",
                        "marks_lost": st.column_config.NumberColumn("Marks lost", format="%.2f"),
                    },
                    alt="Table of execution risk triggers, subject breakdown, question counts, and marks lost",
                )
            else:
                if diag.get("is_summary_report"):
                    st.info(
                        "Summary PDFs (like ExamGOAL) don't list per-question slips, option switches, or timestamps. "
                        "Tag your actual mistake reasons below in **Question-level error audit** (e.g. `Unit / % vs Decimal Slip` or `Marked Wrong Option (Known Answer)`) and click **Apply mistake tags** to update this chart.",
                        title="No automatic behavioral triggers in summary PDF",
                    )
                else:
                    st.success("No execution risks flagged at the current probability threshold.")

    with col_right:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader("Subject loss & skipped potential", anchor=False)
                show_skipped = st.toggle(
                    "Include skipped marks",
                    value=True,
                )
            if show_skipped and not diag["subject_overview"].empty:
                chart_df = diag["subject_overview"][
                    [
                        "subject",
                        "execution_marks_lost",
                        "conceptual_marks_lost",
                        "skipped_marks_left",
                    ]
                ]
                series_cfg = [
                    {
                        "type": "bar",
                        "name": "Execution risk",
                        "stack": "loss",
                        "encode": {"x": "subject", "y": "execution_marks_lost"},
                    },
                    {
                        "type": "bar",
                        "name": "Conceptual gap",
                        "stack": "loss",
                        "encode": {"x": "subject", "y": "conceptual_marks_lost"},
                    },
                    {
                        "type": "bar",
                        "name": "Skipped marks left",
                        "stack": "loss",
                        "encode": {"x": "subject", "y": "skipped_marks_left"},
                    },
                ]
            else:
                chart_df = diag["subject_breakdown"][
                    ["subject", "execution_marks_lost", "conceptual_marks_lost"]
                ]
                series_cfg = [
                    {
                        "type": "bar",
                        "name": "Execution risk",
                        "stack": "loss",
                        "encode": {"x": "subject", "y": "execution_marks_lost"},
                    },
                    {
                        "type": "bar",
                        "name": "Conceptual gap",
                        "stack": "loss",
                        "encode": {"x": "subject", "y": "conceptual_marks_lost"},
                    },
                ]

            if not chart_df.empty:
                st.echarts_chart(
                    {
                        "legend": {"top": 0, "left": "center"},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": chart_df},
                        "xAxis": {
                            "type": "category",
                            "axisLabel": {"interval": 0, "rotate": 30, "margin": 10},
                        },
                        "yAxis": {
                            "type": "value",
                            "name": "Marks",
                            "nameLocation": "middle",
                            "nameGap": 36,
                        },
                        "grid": {"containLabel": True, "left": 46, "right": 16, "top": 54, "bottom": 16},
                        "series": series_cfg,
                    },
                    height=340,
                    alt="Stacked bar chart comparing execution risk, conceptual loss, and skipped marks left across subjects",
                )
            else:
                st.info("No wrong attempts recorded in this mock test.")

    # Subject diagnostic summary (all subjects: Accuracy, Time vs Budget, Skipped Marks, Exec vs Concept)
    with st.container(border=True):
        st.subheader("Subject diagnostic summary", anchor=False)
        if not diag["subject_overview"].empty:
            st.dataframe(
                diag["subject_overview"],
                hide_index=True,
                column_config={
                    "subject": "Subject",
                    "attempted_str": "Attempted",
                    "accuracy_pct": st.column_config.NumberColumn("Accuracy %", format="%.1f%%"),
                    "time_vs_budget": "Time / Budget",
                    "wrong_count": "Wrong Qs",
                    "execution_marks_lost": st.column_config.NumberColumn("Exec. loss", format="%.2f"),
                    "conceptual_marks_lost": st.column_config.NumberColumn("Concept loss", format="%.2f"),
                    "skipped_marks_left": st.column_config.NumberColumn("Skipped marks", format="%.2f"),
                    "recommendation": "Focus area",
                },
                alt="All-subject summary showing accuracy, pacing vs budget, execution vs conceptual loss, and skipped marks left",
            )

    with st.container(border=True):
        st.subheader("Question-level error audit", anchor=False)
        st.caption(
            "Edit **Mistake reason**, **Difficulty**, or **Time (s)** on any wrong question and click **Apply mistake tags & recalculate**."
        )
        q_df = (
            diag["flagged_questions"]
            .drop(columns=["trap_type"], errors="ignore")
            .sort_values("question_num")
            .reset_index(drop=True)
        )
        if not q_df.empty:
            q_df["classification"] = q_df["predicted_execution_error"].map(
                {1: "Execution error", 0: "Conceptual gap"}
            )
            if diag.get("is_summary_report"):
                display_cols = [
                    "question_num",
                    "subject",
                    "q_type",
                    "user_mistake_reason",
                    "difficulty",
                    "time_spent_sec",
                    "pace_pct",
                    "marks_lost_opportunity",
                    "execution_risk_prob",
                    "classification",
                    "primary_trigger",
                ]
                disabled_cols = [
                    "question_num",
                    "subject",
                    "q_type",
                    "pace_pct",
                    "marks_lost_opportunity",
                    "execution_risk_prob",
                    "classification",
                    "primary_trigger",
                ]
            else:
                display_cols = [
                    "question_num",
                    "subject",
                    "q_type",
                    "user_mistake_reason",
                    "difficulty",
                    "time_spent_sec",
                    "pace_pct",
                    "test_minute",
                    "answer_changes",
                    "marks_lost_opportunity",
                    "execution_risk_prob",
                    "classification",
                    "primary_trigger",
                ]
                disabled_cols = [
                    "question_num",
                    "subject",
                    "q_type",
                    "pace_pct",
                    "test_minute",
                    "marks_lost_opportunity",
                    "execution_risk_prob",
                    "classification",
                    "primary_trigger",
                ]
            editor_df = q_df[display_cols].copy()

            with st.form(key=f"audit_form_{mock_edit_key}"):
                edited_df = st.data_editor(
                    editor_df,
                    hide_index=True,
                    disabled=disabled_cols,
                    column_config={
                        "question_num": st.column_config.NumberColumn("Q#", pinned=True),
                        "subject": "Subject",
                        "q_type": "Type",
                        "user_mistake_reason": st.column_config.SelectboxColumn(
                            "Mistake reason",
                            options=MISTAKE_REASON_OPTIONS,
                            required=True,
                        ),
                        "difficulty": st.column_config.SelectboxColumn(
                            "Difficulty",
                            options=DIFFICULTIES,
                            required=True,
                        ),
                        "time_spent_sec": st.column_config.NumberColumn(
                            "Time (s)", min_value=1.0, max_value=900.0, format="%.1f"
                        ),
                        "pace_pct": st.column_config.NumberColumn(
                            "Pace vs Exp (%)", format="%.0f%%"
                        ),
                        "test_minute": st.column_config.NumberColumn("Test min", format="%.1f"),
                        "answer_changes": st.column_config.NumberColumn(
                            "Switches", min_value=0, max_value=10, step=1
                        ),
                        "marks_lost_opportunity": st.column_config.NumberColumn(
                            "Marks lost", format="%.2f"
                        ),
                        "execution_risk_prob": st.column_config.ProgressColumn(
                            "Execution risk", min_value=0.0, max_value=1.0, format="%.2f"
                        ),
                        "classification": "Classification",
                        "primary_trigger": "Likely trigger",
                    },
                    key=f"editor_{mock_edit_key}",
                    alt="Editable question-by-question audit of wrong attempts for tagging mistake reasons",
                )
                submitted = st.form_submit_button(
                    "Apply mistake tags & recalculate",
                    type="primary",
                    icon=":material/check:",
                )

            if submitted:
                new_overrides: dict[int, dict[str, object]] = {}
                for _, erow in edited_df.iterrows():
                    override_entry: dict[str, object] = {
                        "mistake_reason": str(erow["user_mistake_reason"]),
                        "difficulty": str(erow["difficulty"]),
                        "time_spent_sec": float(erow["time_spent_sec"]),
                    }
                    if "answer_changes" in edited_df.columns:
                        override_entry["answer_changes"] = int(erow["answer_changes"])
                    new_overrides[int(erow["question_num"])] = override_entry
                st.session_state["mistake_overrides"][mock_edit_key] = new_overrides
                st.rerun()

            st.download_button(
                "Download enriched mock CSV",
                data=mock_df.to_csv(index=False).encode("utf-8"),
                file_name=f"gate_mock_{selected_mock_id}_tagged.csv",
                mime="text/csv",
                icon=":material/download:",
            )

elif view == "Progress & fatigue":
    with st.container(border=True):
        st.subheader("Actual vs. conceptual potential marks across mocks", anchor=False)
        trend_df = default_summaries_df[
            ["mock_id", "actual_marks", "potential_marks", "recoverable_marks"]
        ].copy()
        trend_df["mock_label"] = "M" + trend_df["mock_id"].astype(str)
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "dataset": {
                    "source": trend_df[["mock_label", "actual_marks", "potential_marks"]]
                },
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "Marks (out of 100)"},
                "series": [
                    {
                        "type": "line",
                        "name": "Actual marks",
                        "encode": {"x": "mock_label", "y": "actual_marks"},
                    },
                    {
                        "type": "line",
                        "name": "Conceptual potential",
                        "encode": {"x": "mock_label", "y": "potential_marks"},
                    },
                ],
            },
            height=340,
            alt="Line chart showing actual marks compared to conceptual potential across mock tests",
        )

    with st.container(border=True):
        st.subheader("Fatigue curve: execution-error rate across the 180-minute exam", anchor=False)
        eng_df = engineer_question_features(active_attempts_df)
        wrong_all = eng_df[(eng_df["attempted"] == 1) & (eng_df["is_correct"] == 0)].copy()
        if "is_execution_error" not in wrong_all.columns and len(wrong_all) > 0:
            clf_cols = CLF_NUMERIC_FEATURES + CLF_CATEGORICAL_FEATURES
            wrong_all["is_execution_error"] = (
                clf_pipe.predict_proba(wrong_all[clf_cols])[:, 1] >= prob_threshold
            ).astype(int)
        wrong_all["time_window"] = pd.cut(
            wrong_all["test_minute"],
            bins=[0, 45, 90, 135, 150, 180],
            labels=["0-45 min", "45-90 min", "90-135 min", "135-150 min", "150-180 min"],
        )
        fatigue_df = (
            wrong_all.groupby("time_window", observed=False, as_index=False)
            .agg(
                execution_error_rate=("is_execution_error", "mean"),
                wrong_count=("question_num", "count"),
            )
        )
        fatigue_df["time_window"] = fatigue_df["time_window"].astype(str)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": fatigue_df[["time_window", "execution_error_rate"]]},
                "xAxis": {
                    "type": "category",
                    "axisLabel": {"interval": 0},
                },
                "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
                "series": [
                    {
                        "type": "bar",
                        "name": "Execution error share",
                        "encode": {"x": "time_window", "y": "execution_error_rate"},
                    }
                ],
            },
            height=300,
            alt="Bar chart showing execution error rate rising in the final 150-180 minute window",
        )

else:
    st.subheader("CampusX ML pipeline benchmark & learned feature weights", anchor=False)
    ds = metrics_report["dataset"]
    with st.container(horizontal=True):
        st.metric("Mocks trained", ds["n_mocks"], border=True)
        st.metric("Question rows", ds["total_question_rows"], border=True)
        st.metric("Wrong attempt rows", ds["wrong_attempts_rows"], border=True)
        st.metric(
            "Execution error rate",
            f"{ds['execution_error_rate_in_wrong'] * 100:.1f}%",
            border=True,
        )

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.markdown("**Classification benchmark (Execution Error vs. Conceptual Gap)**")
            clf_table = (
                pd.DataFrame(metrics_report["classification"])
                .T[["accuracy", "precision", "recall", "f1", "roc_auc", "cv_f1_mean"]]
                .reset_index()
                .rename(columns={"index": "model"})
            )
            st.dataframe(
                clf_table,
                hide_index=True,
                alt="Comparison of Logistic Regression, Decision Tree, and Random Forest classification metrics",
            )

            cm = metrics_report["classification"]["logistic"]["confusion_matrix"]
            cm_df = pd.DataFrame(
                cm,
                index=["Actual Conceptual (0)", "Actual Execution Error (1)"],
                columns=["Pred Conceptual (0)", "Pred Execution Error (1)"],
            )
            st.caption("Logistic Regression confusion matrix (holdout mocks):")
            st.table(cm_df, border="horizontal", width="content", alt="Confusion matrix for Logistic Regression")

    with col_b:
        with st.container(border=True):
            st.markdown("**Regression benchmark (Recoverable marks)**")
            reg_table = (
                pd.DataFrame(metrics_report["regression"])
                .T[["mae", "rmse", "r2", "cv_r2_mean"]]
                .reset_index()
                .rename(columns={"index": "model"})
            )
            st.dataframe(
                reg_table,
                hide_index=True,
                alt="Comparison of Linear, Ridge, Lasso, ElasticNet, and Polynomial Ridge regression metrics",
            )

            weights_df = pd.DataFrame(
                metrics_report["classification"]["logistic"]["top_features"]
            )
            st.caption("Top Logistic Regression weights driving execution-risk probability:")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": weights_df},
                    "xAxis": {"type": "value"},
                    "yAxis": {"type": "category", "inverse": True},
                    "grid": {"containLabel": True, "left": 12, "right": 24, "top": 16, "bottom": 24},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "weight", "y": "feature"},
                        }
                    ],
                },
                height=max(240, 40 + 26 * len(weights_df)),
                alt="Horizontal bar chart of top positive and negative Logistic Regression feature weights",
            )
