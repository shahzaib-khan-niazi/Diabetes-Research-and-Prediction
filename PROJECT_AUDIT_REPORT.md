# Project Audit Report: Diabetes Risk Prediction & Statistical Analysis

**Project Directory:** `C:\Users\shahz\OneDrive\Desktop\Diabetes_Risk_Prediction`  
**Audit Date:** December 17, 2026  
**Dataset:** CDC Diabetes Health Indicators (UCI Machine Learning Repository ID: 891, DOI: `10.24432/C53919`)

---

## 1. What Already Exists

A functional baseline statistical and machine learning project is already present in the workspace:

- **Dataset & Metadata (`data/`):**
  - `data/dataset.csv`: 253,680 observations × 22 integer/numeric columns (21 predictors + 1 binary target `Diabetes_binary`), 0 missing values.
  - `data/uci_metadata.json`: Official UCI variable definitions and dataset metadata (`uci_id: 891`, `num_instances: 253680`, `num_features: 21`).
- **Pipeline Script & Configuration:**
  - `run_analysis.py` (600 lines): End-to-end monolithic script performing data loading, descriptive stats, 13 PNG exploratory/evaluation plots, Chi-square + Cramér's V, Welch's *t*-test + Mann-Whitney *U*, multivariable `statsmodels.Logit` with VIFs, and 4 ML classifiers (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier`) on an 80:20 stratified split.
  - `requirements.txt`: Lists core Python dependencies (`pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `python-docx`, `nbformat`, `nbconvert`, `ipykernel`, `ucimlrepo`, `joblib`).
  - `README.md`: Documents project structure, UCI source, and key findings.
- **Notebook (`notebooks/`):**
  - `notebooks/Diabetes_Analysis.ipynb`: Single 21-section executed notebook.
- **Outputs (`outputs/` and `models/`):**
  - `outputs/tables/`: 5 CSV files (`numerical_descriptive_stats.csv`, `categorical_descriptive_stats.csv`, `chi_square_results.csv`, `numerical_tests_results.csv`, `logistic_regression_results.csv`).
  - `outputs/model_results/`: 5 files (`data_summary.json`, `logistic_regression_fit.json`, `model_comparison.csv`, `feature_importance.csv`, `classification_reports.txt`).
  - `outputs/figures/`: 13 PNG figures (`fig1`–`fig13`).
  - `models/`: 4 trained `.joblib` model files (`logistic_regression.joblib`, `decision_tree.joblib`, `random_forest.joblib`, `xgboost.joblib`).
- **Word Report:**
  - `Diabetes_Research_Report_Final.docx`: Previously generated 18-section assignment Word report.

---

## 2. What Is Correctly Implemented

- **Data Integrity & Imbalance Handling:** All 253,680 records and 0 missing values are verified; the 24,206 duplicate rows (9.54%) are appropriately retained rather than erroneously dropped; `Diabetes_binary` class imbalance (218,334 [86.07%] vs. 35,346 [13.93%], 6.18:1 ratio) is preserved in the 80:20 stratified split (`train n = 202,944`, `test n = 50,736`).
- **No Data Leakage in ML:** `StandardScaler` for Logistic Regression is wrapped inside a `sklearn.pipeline.Pipeline` fit only on training folds; `scale_pos_weight = 6.177` for XGBoost is computed from `y_train` only.
- **Effect Sizes & Non-Parametric Tests:** Bivariate tests already pair *p*-values with Cramér's *V*, Cohen's *d*, and rank-biserial *r* alongside Mann-Whitney *U* tests.
- **Multivariable Logistic Regression:** Properly includes intercept, 95% CIs, odds ratios, and VIF diagnostics (max VIF = 1.796).

---

## 3. What Is Incomplete

1. **Modular Architecture (`src/`):** Analysis logic is monolithic inside `run_analysis.py`; there are no modular `src/` packages (`data`, `preprocessing`, `statistics`, `regression`, `machine_learning`, `evaluation`, `visualization`), `config/`, `tests/`, or `logs/`.
2. **Multiple-Testing Correction:** Inferential tables lack Benjamini-Hochberg False Discovery Rate (FDR) adjusted *p*-values (`q`-values) and confidence intervals for group differences/effect sizes.
3. **Extended ML Evaluation & Explainability:** Missing Specificity, PR-AUC (Average Precision), Precision-Recall curves, calibration plots (Brier score + reliability curves), and SHAP explainability (global importance, summary plot, individual prediction explanation).
4. **Publication-Quality Tables & Exports:** Missing formal Tables 1–13 in unified CSV, multi-sheet Excel workbook (`.xlsx`), and LaTeX (`.tex`) formats.
5. **Vector Figures & Workflow Diagram:** Figures exist only as PNGs (`fig1`–`fig13`); missing vector PDF/SVG exports, study workflow diagram, Chi-square/Cramér's *V* chart, Odds Ratio forest plot, PR curves, calibration curves, and SHAP summary plot.
6. **7-Notebook Suite:** Only a single combined notebook exists rather than the 7 focused, executed notebooks (`01` through `07`).
7. **26-Section Academic Report (DOCX + PDF):** No PDF version exists, and the report needs expansion to the full 26-section research-paper structure with APA 7th edition citations.
8. **Interactive Research Platform (`app.py`):** No Streamlit web application or deployment configuration exists.
9. **Automated Tests (`tests/`):** No `pytest` suite exists to verify data integrity, statistical outputs, model artifacts, or report/app readiness.

---

## 4. What Contains Errors or Discrepancies

1. **BRFSS Survey Year Discrepancy:** `README.md`, `run_analysis.py`, `notebooks/Diabetes_Analysis.ipynb`, and the pre-generated PNG titles (`fig1`, `fig9`) label the dataset as **CDC BRFSS 2014**. However, `data/dataset.csv` and `data/uci_metadata.json` contain no embedded year field, and upstream UCI/Kaggle curation (Teboul, 2021) documents the 253,680-record dataset as derived from **CDC BRFSS 2015**. This must be transparently documented and corrected in new outputs.
2. **Notebook vs. Modular Reproducibility:** `notebooks/Diabetes_Analysis.ipynb` is a single large file rather than modularly linked to a tested `src/` package.
3. **Deployment Readiness:** `run_analysis.py` uses `os.path.dirname(os.path.abspath(__file__))`, which is good, but `requirements.txt` lacks `streamlit`, `plotly`, `openpyxl`, `shap`, `reportlab`, and `pytest` needed for the full platform.

---

## 5. What Needs Improvement

- **Statistical Rigor:** Add Benjamini-Hochberg FDR correction, 95% CIs on Cramér's *V* / mean differences, Hosmer-Lemeshow / Brier / calibration diagnostics for Logistic Regression, and explicit reference-category documentation for all 21 predictors.
- **ML Diagnostics:** Add PR-AUC, Specificity, Brier score, calibration curves, CV summary table (mean ± SD across folds), hyperparameter search summary table, and SHAP TreeExplainer analysis on XGBoost.
- **Publication Formatting:** Standardize all 13+ tables into clean academic CSVs, a formatted multi-sheet Excel workbook (`outputs/tables/Research_Tables.xlsx`), and `.tex` files, and export all 14+ figures at 300 DPI PNG + vector PDF/SVG.
- **UI/UX:** Build a 9-page medical-research-themed Streamlit dashboard (`app.py`) with custom CSS, subtle generated medical analytics header/background assets, interactive Plotly charts, live prediction with SHAP-style feature contribution explanation, and one-click report/data downloads.

---

## 6. New Analyses and Outputs to Be Created

- `config/config.yaml` / `config/settings.py`: Centralized configuration, variable dictionary, reference categories, and reproducible seeds (`RANDOM_STATE = 42`).
- `src/` modules: `data`, `preprocessing`, `statistics`, `regression`, `machine_learning`, `evaluation`, `visualization`, plus `run_pipeline.py` master orchestrator.
- `outputs/tables/`: Publication Tables 1–13 (CSV), `Research_Tables.xlsx` (multi-sheet formatted workbook), and `latex/*.tex`.
- `outputs/figures/`: 14+ publication-quality figures in `png/` (300 DPI), `pdf/`, and `svg/`.
- `notebooks/`: 7 fully executed notebooks (`01_Data_Understanding_and_Quality.ipynb` through `07_Final_Research_Results.ipynb`).
- `reports/`: 26-section academic research report in both `.docx` and `.pdf`.
- `app.py` + `.streamlit/config.toml` + `assets/`: 9-page Streamlit Community Cloud-ready research dashboard.
- `tests/` + `QUALITY_CHECK_REPORT.md`: Automated `pytest` suite and verification log.
