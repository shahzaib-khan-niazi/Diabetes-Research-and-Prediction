# Risk Factors and Prediction of Diabetes in Adults in the United States

## Project Overview

A reproducible, research-grade biostatistical and machine learning platform analyzing the **CDC Diabetes Health Indicators** dataset (**253,680** observations, **21** predictors, **0** missing values) from the **UCI Machine Learning Repository** (ID: 891, DOI: `10.24432/C53919`).

> **Provenance Note:** Local files (`data/dataset.csv`, `data/uci_metadata.json`) do not embed a survey year; upstream Kaggle/UCI curation (Teboul, 2021) attributes this 253,680-record extract to **CDC BRFSS 2015**, whereas earlier local assignment scripts referenced **2014**.

---

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the complete statistical & ML pipeline:**
   ```bash
   python run_pipeline.py
   ```
3. **Run automated QA tests:**
   ```bash
   python -m pytest tests/test_pipeline.py -v
   ```
4. **Launch the 9-page Streamlit Research Dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## Key Verified Findings

- **Target (`Diabetes_binary`):** 218,334 (86.07%) No Diabetes vs. 35,346 (13.93%) Prediabetes/Diabetes (6.18:1 imbalance ratio).
- **Inferential & Multivariable Logistic Regression:** McFadden's Pseudo-$R^2 = 0.2083$, Nagelkerke $R^2 = 0.2939$, LLR $\chi^2 = 42,663.41$ ($p < 0.0001$), max VIF $= 1.796$. Key independent correlates: `HighBP` (OR = 2.1331), `HighChol` (OR = 1.7834), `GenHlth` (OR = 1.7091), male `Sex` (OR = 1.2945), `HeartDiseaseorAttack` (OR = 1.2466), `Age` (OR = 1.1316 per one-category increase in the ordinal age variable), and `BMI` (OR = 1.0628).
- **Machine Learning (Untouched Test Set, $n = 50,736$, threshold $= 0.50$):**
  - **XGBoost:** Highest **ROC-AUC (0.8271)**, **PR-AUC (0.4247)**, and **Recall (0.7949)**.
  - **Random Forest:** Highest **Accuracy (0.7401)**, **Precision (0.3187)**, **Specificity (0.7369)**, and **F1-score (0.4491)** (ROC-AUC = 0.8245).
  - **Logistic Regression:** ROC-AUC **0.8196**, Recall **0.7611**, F1 **0.4413**.
  - **Decision Tree:** ROC-AUC **0.8140**, Recall **0.7728**, F1 **0.4290**.

See [PROJECT_AUDIT_REPORT.md](PROJECT_AUDIT_REPORT.md), [QUALITY_CHECK_REPORT.md](QUALITY_CHECK_REPORT.md), and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for full details.
