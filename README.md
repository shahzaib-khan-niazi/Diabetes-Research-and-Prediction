# Risk Factors and Prediction of Diabetes in Adults in the United States

## Project Overview

A reproducible, research-grade biostatistical and machine learning platform analyzing the **CDC Diabetes Health Indicators** dataset (**253,680** observations, **21** predictors, **0** missing values) from the **UCI Machine Learning Repository** (ID: 891, DOI: `10.24432/C53919`).

> **Provenance Note:** Local files (`data/dataset.csv`, `data/uci_metadata.json`) do not embed a survey year; upstream Kaggle/UCI curation (Teboul, 2021) attributes this 253,680-record extract to **CDC BRFSS 2015**, whereas earlier local assignment scripts referenced **2014**.

---

## Quick Start

1. **Install dependencies (Python 3.11):**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the complete statistical & Nested 5×5 Stratified CV pipeline:**
   ```bash
   python run_pipeline.py
   ```
3. **Run automated QA tests:**
   ```bash
   python -m pytest tests/test_pipeline.py -v
   ```
4. **Launch the Streamlit Research Dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## Cross-Validation & Evaluation Methodology

- **Ordinary Cross-Validation** evaluates a fixed hyperparameter configuration across folds.
- **Hyperparameter Tuning** searches candidate hyperparameters; evaluating those tuned parameters on the same training folds introduces optimistic bias.
- **Nested 5×5 Stratified Cross-Validation (Implemented Here):** Uses **5 outer stratified folds** for unbiased generalization estimation and **5 inner stratified folds** inside each outer training fold for hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV` optimizing `ROC-AUC`), with `StandardScaler` (`ColumnTransformer` + `Pipeline`) and `scale_pos_weight` fitted strictly inside outer training folds.
- **Independent Test-Set Evaluation:** The 20% stratified holdout (`n = 50,736`) remains untouched during all nested CV loops and is evaluated **once** after final tuning on `X_train` (`n = 202,944`).

> Note: Cross-validation SD reflects fold-to-fold variability (not a confidence interval), and nested CV does not eliminate dataset-level biases (self-report, cross-sectional design, unweighted sampling).

---

## Key Verified Findings

- **Target (`Diabetes_binary`):** 218,334 (86.07%) No Diabetes vs. 35,346 (13.93%) Prediabetes/Diabetes (6.18:1 imbalance ratio).
- **Inferential & Multivariable Logistic Regression:** McFadden's Pseudo-$R^2 = 0.2083$, Nagelkerke $R^2 = 0.2939$, LLR $\chi^2 = 42,663.41$ ($p < 0.0001$), max VIF $= 1.796$. Key independent correlates: `HighBP` (OR = 2.1331), `HighChol` (OR = 1.7834), `GenHlth` (OR = 1.7091), male `Sex` (OR = 1.2945), `HeartDiseaseorAttack` (OR = 1.2466), `Age` (OR = 1.1316 per one-category increase in the ordinal age variable), and `BMI` (OR = 1.0628).
- **Nested 5×5 Stratified CV (Outer-Fold Mean ± SD):**
  - **XGBoost:** ROC-AUC **0.8308 ± 0.0025**, PR-AUC **0.4366 ± 0.0078**, Recall **0.7954 ± 0.0053**, F1 **0.4434 ± 0.0016**.
  - **Random Forest:** ROC-AUC **0.8283 ± 0.0025**, PR-AUC **0.4308 ± 0.0072**, F1 **0.4521 ± 0.0012**, Accuracy **0.7465 ± 0.0009**.
  - **Logistic Regression:** ROC-AUC **0.8233 ± 0.0016**, PR-AUC **0.4061 ± 0.0046**, F1 **0.4431 ± 0.0016**.
  - **Decision Tree:** ROC-AUC **0.8164 ± 0.0022**, PR-AUC **0.4067 ± 0.0072**, F1 **0.4307 ± 0.0034**.
- **Independent Test Set ($n = 50,736$, threshold $= 0.50$):**
  - **XGBoost:** Highest **ROC-AUC (0.8273)**, **PR-AUC (0.4248)**, and **Recall (0.7956)**.
  - **Random Forest:** Highest **Accuracy (0.7458)**, **Precision (0.3227)**, **Specificity (0.7450)**, and **F1-score (0.4513)** (ROC-AUC = 0.8245).
  - **Logistic Regression:** ROC-AUC **0.8196**, Recall **0.7611**, F1 **0.4413**.
  - **Decision Tree:** ROC-AUC **0.8140**, Recall **0.7728**, F1 **0.4290**.

See [PROJECT_AUDIT_REPORT.md](PROJECT_AUDIT_REPORT.md), [QUALITY_CHECK_REPORT.md](QUALITY_CHECK_REPORT.md), and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for full details.
