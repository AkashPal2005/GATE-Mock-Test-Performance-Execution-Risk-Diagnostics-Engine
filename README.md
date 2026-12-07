# GATE Mock Test Performance & Execution-Risk Diagnostics Engine

An end-to-end machine learning project built to align with **CampusX — 100 Days of Machine Learning (Lectures 1–75+)** and tailored for **GATE aspirants**.

It answers two questions after every mock test:
1. **Why did I lose marks?** (`LogisticRegression` question-level classifier separating *Preventable Execution Errors* from *Conceptual Gaps*, with Confusion Matrix, Precision, Recall, and F1 evaluation)
2. **What is my true conceptual potential and which habit costs me the most marks?** (`Ridge` / `Lasso` / `ElasticNet` regression predicting `recoverable_marks` from mock-level pacing and behavior)

---

## CampusX Playlist Alignment

| Module | Concepts Applied |
| :--- | :--- |
| **Lectures 1–50** | EDA, Missing Data Imputation (`SimpleImputer`), `OneHotEncoder`, `StandardScaler`, `ColumnTransformer`, `Pipeline` |
| **Lectures 51–68** | Linear Regression, Polynomial Features, **Ridge**, **Lasso**, **ElasticNet**, cross-validation (`KFold`) |
| **Lectures 70–75+** | **Logistic Regression** (`class_weight="balanced"`), Confusion Matrix, Precision, Recall, F1-Score, ROC-AUC |
| **V2 Upgrade (Next Weeks)** | `DecisionTreeClassifier` & `RandomForestClassifier` (already wired in `pipelines.py` for comparison!) |

---

## Project Structure

```text
gate-diagnostics-engine/
├── data/raw/                      # Generated or real question_attempts.csv & mock_summaries.csv
├── models/                        # Saved joblib Pipelines + metrics_report.json
├── notebooks/
│   └── 01_campusx_walkthrough.ipynb
├── src/gate_diagnostics/
│   ├── constants.py               # Official 65-Q / 100-M GATE pattern & feature schemas
│   ├── data_generator.py          # Synthetic 60-mock GATE test simulator
│   ├── features.py                # Shared question & mock-level feature engineering
│   ├── pdf_parser.py              # CSV & PDF (tabular + response-sheet) upload parser
│   ├── pipelines.py               # ColumnTransformer + Logistic/Tree/RF & Ridge/Lasso/ElasticNet
│   ├── train.py                   # GroupShuffleSplit + GroupKFold / KFold training & metrics
│   └── diagnostics.py             # Post-mock report, trigger breakdown & action rules
├── tests/                         # Pytest unit, PDF parser, & Streamlit AppTest suite
├── app.py                         # Interactive Streamlit Diagnostics Dashboard
└── requirements.txt
```

---

## Quickstart

1. **Activate the virtual environment** (from the project root):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Generate data & train all ML pipelines**:
   ```powershell
   $env:PYTHONPATH="src"; python -m gate_diagnostics.train
   ```
3. **Run tests**:
   ```powershell
   pytest -v
   ```
4. **Launch the Streamlit Dashboard**:
   ```powershell
   $env:PYTHONPATH="src"; streamlit run app.py
   ```

---

## Using Your Own Mock Test Logs (CSV or PDF)

Upload either a **`.csv`** or a text-based **`.pdf`** in the Streamlit sidebar (you can also download sample CSV/PDF files directly from the sidebar's **Sample CSV / PDF formats** button):

1. **CSV / Tabular PDF:** Columns such as `question_num, subject, q_type, difficulty, attempted, is_correct, marks_awarded, time_spent_sec, test_minute, answer_changes, revisit_count, rolling_topic_acc, trap_type` (common aliases like `Q#`, `Topic`, `Type`, `Marks` are normalized automatically, and optional behavioral fields get sensible defaults).
2. **GATE Response-Sheet Style PDF:** Text blocks containing `Q.1`, `Question Type : MCQ/MSQ/NAT`, `Status : Answered / Not Answered`, `Chosen Option` vs `Correct Option`, or `Marks`. *(Scanned image-only PDFs are not supported without OCR.)*
