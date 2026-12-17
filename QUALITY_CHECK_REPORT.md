# Quality Check Report

**Date:** December 18, 2026  
**Project:** Risk Factors and Prediction of Diabetes Among US Adults: A Statistical and Machine Learning Approach

---

## 1. Automated & Manual Tests Performed

| Test Category | Command / Method | Result |
|---|---|---|
| Dataset Integrity & Metadata | `pytest tests/test_pipeline.py::test_dataset_integrity`, `test_uci_metadata_loads` | **PASSED** (`253,680 × 22`, 0 missing, 24,206 duplicates, 218,334 vs. 35,346) |
| Nested 5×5 Stratified CV & Pipeline | `python run_pipeline.py` | **PASSED** (20 outer-fold evaluations across 4 models, 5 inner folds each, untouched test evaluation `n = 50,736`) |
| Nested CV CSV Outputs | `pytest tests/test_pipeline.py::test_nested_cv_outputs` | **PASSED** (`nested_cv_fold_results.csv` [20 rows], `nested_cv_summary.csv`, `nested_cv_best_parameters.csv`, `final_test_set_results.csv`, `final_confusion_matrices.csv`) |
| Publication Tables & Workbook | `pytest tests/test_pipeline.py::test_tables_and_excel_exist` | **PASSED** (20 CSVs, `Research_Tables.xlsx`, 20 `.tex` files) |
| Figures (PNG, PDF, SVG) | `pytest tests/test_pipeline.py::test_figures_exist_all_formats` | **PASSED** (19 PNG at 300 DPI, 19 PDF, 19 SVG, including `fig16`–`fig19` Nested CV plots) |
| Saved ML Models & Multi-Model SHAP | `pytest tests/test_pipeline.py::test_models_and_results`, `test_patient_shap_all_four_models` | **PASSED** (all 4 models load and produce valid predictions & SHAP explanations) |
| Table 3 Dynamic CSV Filtering | `pytest tests/test_pipeline.py::test_table3_filtered_csv_export` | **PASSED** (`Diabetes_binary`, `HighBP`, and `All`) |
| 7 Jupyter Notebooks Execution | `nbconvert --to notebook --execute --inplace` on `01`–`07` | **PASSED** (all 7 notebooks executed with saved outputs) |
| Academic Reports (DOCX & PDF) | `pytest tests/test_pipeline.py::test_reports_notebooks_and_app` | **PASSED** (`Diabetes_Research_Report_Academic.docx` & `.pdf` verified) |
| Streamlit Dashboard Startup | `streamlit run app.py --server.port 8512 --server.headless true` | **PASSED** (`HTTP Status: 200`) |

---

## 2. Cross-Validation Methodology Audit & Fix

1. **Original Issue Identified:** The initial `run_ml_pipeline` loaded models tuned on `X_train` and then evaluated 5-fold CV on the same `X_train`, introducing optimistic bias into CV metrics; `RandomForestClassifier` also used 3-fold inner CV while other models used 5-fold CV, and `scale_pos_weight` was computed on full `y_train`.
2. **Backup Preserved:** Original methodology outputs were backed up to `outputs/model_results/original_methodology_backup/` and `outputs/tables/original_methodology_backup/`.
3. **Nested 5×5 Stratified CV Implemented:**
   - Identical **5-fold Stratified Outer CV** and **5-fold Stratified Inner CV** (`random_state=42`) across all 4 models.
   - Preprocessing wrapped in `ColumnTransformer` + `Pipeline` (`StandardScaler` for Logistic Regression; `passthrough` for tree models) fitted strictly on outer training folds.
   - `scale_pos_weight` for XGBoost computed strictly from each outer training fold (`6.1769`–`6.1772`).
   - Independent test set (`n = 50,736`) remained completely untouched during nested CV and inner tuning, and was evaluated **once** after final tuning on `X_train`.

---

## 3. Remaining Limitations

- **Cross-Sectional & Self-Reported Data:** Precludes causal inference; `Diabetes_binary` pools prediabetes and diabetes without HbA1c/fasting glucose confirmation.
- **Unweighted Analysis:** UCI release omits BRFSS complex survey weights (`_LLCPWT`, `_STSTR`, `_PSU`).
- **CV SD vs. Confidence Interval:** Outer-fold standard deviations summarize fold-to-fold variability and should not be interpreted as formal confidence intervals.
- **Nested CV Scope:** Nested CV eliminates hyperparameter-selection leakage but does not eliminate dataset-level selection, recall, or survey-design biases.

---

## 4. Exact Reproduction Commands

```bash
pip install -r requirements.txt
python run_pipeline.py
python -m pytest tests/test_pipeline.py -v
streamlit run app.py
```
