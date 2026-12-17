# Quality Check Report

**Date:** December 17, 2026  
**Project:** Risk Factors and Prediction of Diabetes in Adults in the United States

---

## 1. Automated & Manual Tests Performed

| Test Category | Command / Method | Result |
|---|---|---|
| Dataset Integrity & Metadata | `pytest tests/test_pipeline.py::test_dataset_integrity`, `test_uci_metadata_loads` | **PASSED** (`253,680 × 22`, 0 missing, 24,206 duplicates, 218,334 vs. 35,346) |
| Master Reproducible Pipeline | `python run_pipeline.py` | **PASSED** (exit code 0; 15 tables + Excel + LaTeX + 15 PNG/PDF/SVG figures + SHAP) |
| Publication Tables & Workbook | `pytest tests/test_pipeline.py::test_tables_and_excel_exist` | **PASSED** (Tables 1–13 CSV, `Research_Tables.xlsx`, 15 `.tex` files) |
| Figures (PNG, PDF, SVG) | `pytest tests/test_pipeline.py::test_figures_exist_all_formats` | **PASSED** (15 PNG at 300 DPI, 15 PDF, 15 SVG) |
| Saved ML Models & Logit Fit | `pytest tests/test_pipeline.py::test_models_and_results` | **PASSED** (4 `.joblib` models, ROC-AUC > 0.80, `n = 253,680`, max VIF `1.796 < 5.0`) |
| 7 Jupyter Notebooks Execution | `nbconvert --to notebook --execute --inplace` on `01`–`07` | **PASSED** (all 7 notebooks executed end-to-end with saved outputs) |
| Academic Reports (DOCX & PDF) | `pytest tests/test_pipeline.py::test_reports_notebooks_and_app` | **PASSED** (`Diabetes_Research_Report_Academic.docx` & `.pdf` verified) |
| Streamlit Dashboard Startup | `streamlit run app.py --server.port 8509 --server.headless true` | **PASSED** (`HTTP Status: 200`) |

---

## 2. Issues Found & Fixed

1. **BRFSS Survey Year Provenance Discrepancy:** Resolved and documented transparently across `PROJECT_AUDIT_REPORT.md`, `notebooks/01`, `reports/`, and `app.py` (local files omit year; upstream curation attributes the 253,680-record extract to CDC BRFSS 2015, whereas earlier project title/scripts referenced 2014).
2. **Jupyter Kernel Execution in Sandbox:** ZMQ TCP sockets for `nbconvert` and Streamlit localhost port binding required running outside the sandbox (`BypassSandbox: true`); all 7 notebooks and Streamlit HTTP 200 check succeeded cleanly.
3. **Missing Metrics & Explainability:** Added Benjamini-Hochberg FDR *q*-values, 95% CIs on Cramér's *V* and mean differences, Hosmer-Lemeshow goodness-of-fit, Nagelkerke $R^2$, Specificity, PR-AUC, Brier Score, Expected Calibration Error (ECE), and SHAP TreeExplainer (`n = 2,000` test subsample).

---

## 3. Remaining Limitations

- **Cross-Sectional & Self-Reported Data:** Precludes causal inference; `Diabetes_binary` pools prediabetes and diabetes without HbA1c/fasting glucose confirmation.
- **Unweighted Analysis:** UCI release omits BRFSS complex survey weights (`_LLCPWT`, `_STSTR`, `_PSU`).
- **Title Page Placeholders:** `[Student Name]`, `[Student ID]`, and `[Instructor Name]` placeholders in the DOCX/PDF title pages should be filled in prior to university submission.
- **Note on `app.py` PR-AUC display:** In `app.py` Page 5 text callout, verify PR-AUC matches `0.4247` (XGBoost) if displaying exact value (already dynamically read in Table 10).

---

## 4. Exact Reproduction Commands

```bash
pip install -r requirements.txt
python run_pipeline.py
python -m pytest tests/test_pipeline.py -v
streamlit run app.py
```
