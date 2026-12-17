"""
DIABETES INSIGHTS | Research & Predictive Analytics
9-Page Medical Research Dashboard (Streamlit Community Cloud Ready)
"""

import base64
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

from config.settings import (
    AGE_LABELS, ALL_FEATURES, ASSETS_DIR, DATA_PATH, EDU_LABELS,
    FIG_PNG_DIR, GENHLTH_LABELS, INCOME_LABELS, MODEL_RESULTS_DIR,
    MODELS_DIR, REPORTS_DIR, TABLE_DIR, BASE_DIR
)

st.set_page_config(
    page_title="DIABETES INSIGHTS | Research & Predictive Analytics",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Medical Research CSS & Hero Banner Helper
# ---------------------------------------------------------------------------
def _img_to_b64(path: Path) -> str:
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode("utf-8")
    return ""


HERO_B64 = _img_to_b64(ASSETS_DIR / "medical_analytics_hero.png")

st.markdown(
    """
    <style>
    .stApp { background-color: #F7FAFC; color: #172B3A; }
    section[data-testid="stSidebar"] {
        background-color: #101B2D;
        color: #F7FAFC;
    }
    section[data-testid="stSidebar"] * { color: #F7FAFC !important; }
    .hero-box {
        position: relative;
        border-radius: 14px;
        padding: 2.2rem 2.4rem;
        margin-bottom: 1.5rem;
        color: #FFFFFF;
        box-shadow: 0 8px 24px rgba(16, 27, 45, 0.18);
        background-size: cover;
        background-position: center;
    }
    .kpi-card {
        background: #FFFFFF;
        border-left: 5px solid #247BA0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 10px rgba(16, 27, 45, 0.06);
        margin-bottom: 0.75rem;
    }
    .kpi-title { font-size: 0.82rem; color: #52667A; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.75rem; color: #101B2D; font-weight: 700; margin: 0.15rem 0; }
    .kpi-sub { font-size: 0.80rem; color: #2A9D8F; font-weight: 500; }
    .info-panel {
        background: #EAF3F8;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        border-left: 4px solid #2A9D8F;
        margin: 0.75rem 0;
    }
    .warn-panel {
        background: #FFF4E5;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        border-left: 4px solid #D95F02;
        color: #4A2800;
        margin: 0.75rem 0;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_df_sample():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLE_DIR / name)


@st.cache_data
def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_models():
    return {
        "XGBoost": joblib.load(MODELS_DIR / "xgboost.joblib"),
        "Random Forest": joblib.load(MODELS_DIR / "random_forest.joblib"),
        "Logistic Regression": joblib.load(MODELS_DIR / "logistic_regression.joblib"),
        "Decision Tree": joblib.load(MODELS_DIR / "decision_tree.joblib"),
    }


def render_hero(title: str, subtitle: str):
    bg_style = (
        f"background-image: linear-gradient(90deg, rgba(16,27,45,0.92) 0%, rgba(16,27,45,0.78) 60%, rgba(36,123,160,0.68) 100%), url('data:image/png;base64,{HERO_B64}');"
        if HERO_B64
        else "background: linear-gradient(90deg, #101B2D 0%, #247BA0 100%);"
    )
    st.markdown(
        f"""
        <div class="hero-box" style="{bg_style}">
            <div style="font-size:0.85rem; letter-spacing:0.1em; color:#80CBC4; font-weight:700; text-transform:uppercase;">
                DIABETES INSIGHTS &nbsp;|&nbsp; Research &amp; Predictive Analytics
            </div>
            <h1 style="margin:0.35rem 0 0.5rem 0; color:#FFFFFF; font-size:2.0rem;">{title}</h1>
            <p style="margin:0; color:#E2E8F0; font-size:1.0rem; max-width:850px;">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(title: str, value: str, sub: str):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 Diabetes Insights")
    st.caption("CDC BRFSS Health Indicators Research Platform")
    page = st.radio(
        "Navigation",
        [
            "1. Home / Research Overview",
            "2. Dataset Explorer",
            "3. Statistical Analysis",
            "4. Logistic Regression",
            "5. Machine Learning",
            "6. Model Evaluation",
            "7. Interactive Prediction",
            "8. Research Report",
            "9. Methodology & References",
        ],
    )
    st.markdown("---")
    st.caption("UCI ID: 891 | N = 253,680 | 21 Predictors")
    st.caption("Experimental Research Tool — Not a Clinical Diagnosis")


# ---------------------------------------------------------------------------
# Page 1: Home / Research Overview
# ---------------------------------------------------------------------------
if page.startswith("1."):
    render_hero(
        "Risk Factors and Prediction of Diabetes in Adults in the United States",
        "A reproducible biostatistical and machine learning investigation of 253,680 US adult respondents "
        "from the UCI CDC Diabetes Health Indicators dataset.",
    )
    ds = load_json(MODEL_RESULTS_DIR / "data_summary.json")
    t10 = load_table("table10_ml_performance.csv")
    xgb_auc = float(t10.loc[t10["Model"] == "XGBoost", "Test_ROC_AUC"].values[0])
    rf_f1 = float(t10.loc[t10["Model"] == "Random Forest", "Test_F1"].values[0])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Analytical Sample", f"{ds['n_rows']:,}", "0 Missing Values | 21 Predictors")
    with c2:
        kpi_card("Prediabetes / Diabetes", f"{ds['pct_diabetes_prediabetes']:.2f}%", f"{ds['target_diabetes_prediabetes']:,} Cases (6.18:1 Imbalance)")
    with c3:
        kpi_card("Best ROC-AUC (XGBoost)", f"{xgb_auc:.4f}", "Recall: 0.7949 on Test Set (n=50,736)")
    with c4:
        kpi_card("Best F1-Score (Random Forest)", f"{rf_f1:.4f}", "Accuracy: 0.7401 | Precision: 0.3187")

    st.markdown("### Key Research Highlights")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="info-panel">
            <b>Top Statistical Correlates (Multivariable Logistic Regression):</b><br/>
            • <b>High Blood Pressure (HighBP):</b> OR = 2.1331 (95% CI: 2.07–2.20)<br/>
            • <b>High Cholesterol (HighChol):</b> OR = 1.7834 (95% CI: 1.74–1.83)<br/>
            • <b>General Health (GenHlth):</b> OR = 1.7091 per 1-unit worsening<br/>
            • <b>Age (13 Ordinal Levels):</b> OR = 1.1316 per one-category increase<br/>
            • <b>BMI:</b> OR = 1.0628 per kg/m² increase (Cohen's d = 0.6414)
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="warn-panel">
            <b>Important Methodological Safeguards:</b><br/>
            • <b>Combined Target:</b> <code>Diabetes_binary = 1</code> pools self-reported prediabetes and diabetes (not lab-confirmed HbA1c).<br/>
            • <b>Association ≠ Causation:</b> Cross-sectional survey design precludes causal inference.<br/>
            • <b>Unweighted Sample:</b> UCI release omits BRFSS survey weights (<code>_LLCPWT</code>).
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.image(str(FIG_PNG_DIR / "fig01_study_workflow.png"), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 2: Dataset Explorer
# ---------------------------------------------------------------------------
elif page.startswith("2."):
    render_hero("Dataset Explorer & Data Quality Audit", "Inspection of dimensions, variable coding, missingness, duplicate profiles, and class imbalance.")
    df = load_df_sample()
    ds = load_json(MODEL_RESULTS_DIR / "data_summary.json")
    dq = load_table("data_quality_dictionary.csv")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Rows", f"{ds['n_rows']:,}", "Complete Observations")
    with c2:
        kpi_card("Columns", f"{ds['n_cols']}", "21 Predictors + 1 Target")
    with c3:
        kpi_card("Missing Values", f"{ds['missing_total']}", "0.00% Missingness")
    with c4:
        kpi_card("Duplicate Profiles", f"{ds['n_duplicates']:,}", f"{ds['duplicate_pct']:.2f}% (Retained as Valid)")

    st.subheader("Variable Dictionary & Quality Summary")
    st.dataframe(dq, use_container_width=True, height=380)

    col1, col2 = st.columns([1.1, 1.3])
    with col1:
        st.subheader("Target Class Distribution")
        t_df = load_table("target_imbalance_summary.csv")
        st.dataframe(t_df, use_container_width=True)
        fig = px.bar(
            t_df[t_df["Class"] != "Total"], x="Label", y="Count", color="Label",
            text="Percentage", color_discrete_sequence=["#247BA0", "#D95F02"],
            title="Diabetes_binary Class Balance"
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Dataset Preview (First 100 Rows)")
        st.dataframe(df.head(100), use_container_width=True, height=430)


# ---------------------------------------------------------------------------
# Page 3: Statistical Analysis
# ---------------------------------------------------------------------------
elif page.startswith("3."):
    render_hero("Descriptive & Inferential Statistical Analysis", "Parametric, non-parametric, effect-size, and Benjamini-Hochberg FDR-corrected hypothesis tests.")
    t2 = load_table("table02_numerical_descriptive.csv")
    t3 = load_table("table03_categorical_distribution.csv")
    t4 = load_table("table04_stratified_comparison.csv")
    t5 = load_table("table05_chi_square_cramers_v.csv")
    t6 = load_table("table06_numerical_group_tests.csv")

    tab1, tab2, tab3 = st.tabs(["Descriptive Statistics", "Chi-Square & Cramer's V", "Numerical Group Comparisons"])
    with tab1:
        st.subheader("Table 2: Numerical Variables (Overall & Stratified)")
        st.dataframe(t2, use_container_width=True)
        st.subheader("Table 4: Stratified Comparison by Diabetes Status")
        st.dataframe(t4, use_container_width=True)
        var_sel = st.selectbox("Filter Categorical Distribution (Table 3) by Variable:", t3["Variable"].unique())
        st.dataframe(t3[t3["Variable"] == var_sel], use_container_width=True)
        st.download_button("Download Table 3 (CSV)", t3.to_csv(index=False), "table03_categorical_distribution.csv", "text/csv")

    with tab2:
        st.subheader("Table 5: Pearson Chi-Square Tests, Cramer's V (95% CI), and BH FDR q-values")
        st.dataframe(t5, use_container_width=True)
        fig = px.bar(t5.sort_values("Cramers_V"), x="Cramers_V", y="Variable", orientation="h",
                     color="Cramers_V", color_continuous_scale="Teal", title="Cramer's V Effect Sizes Across Categorical Predictors")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download Table 5 (CSV)", t5.to_csv(index=False), "table05_chi_square_cramers_v.csv", "text/csv")

    with tab3:
        st.subheader("Table 6: Welch's t-Test (Cohen's d) & Mann-Whitney U (Rank-Biserial r)")
        st.dataframe(t6, use_container_width=True)
        st.image(str(FIG_PNG_DIR / "fig04_bmi_comparison.png"), use_container_width=True)
        st.download_button("Download Table 6 (CSV)", t6.to_csv(index=False), "table06_numerical_group_tests.csv", "text/csv")


# ---------------------------------------------------------------------------
# Page 4: Logistic Regression
# ---------------------------------------------------------------------------
elif page.startswith("4."):
    render_hero("Multivariable Binary Logistic Regression", "Adjusted Odds Ratios (95% CI), Wald statistics, VIF multicollinearity checks, and goodness-of-fit.")
    lf = load_json(MODEL_RESULTS_DIR / "logistic_regression_fit.json")
    t7 = load_table("table07_logistic_regression.csv")
    t8 = load_table("table08_adjusted_odds_ratios.csv")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("McFadden Pseudo-R²", f"{lf['pseudo_r2_mcfadden']:.4f}", f"Nagelkerke R²: {lf['pseudo_r2_nagelkerke']:.4f}")
    with c2:
        kpi_card("LLR Chi-Square", f"{lf['llr_chi2']:,.1f}", "p < 0.0001 (N = 253,680)")
    with c3:
        kpi_card("Max VIF", f"{lf['max_vif']:.3f}", "No Multicollinearity (< 5.0)")
    with c4:
        kpi_card("In-Sample Brier / AUC", f"{lf['in_sample_brier_score']:.4f}", f"ROC-AUC: {lf['in_sample_roc_auc']:.4f}")

    st.subheader("Odds Ratio Forest Plot (95% CI)")
    or_plot = t8.sort_values("Odds_Ratio")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=or_plot["Odds_Ratio"], y=or_plot["Variable"], mode="markers",
        marker=dict(color="#247BA0", size=9),
        error_x=dict(
            type="data", symmetric=False,
            array=or_plot["OR_95CI_Upper"] - or_plot["Odds_Ratio"],
            arrayminus=or_plot["Odds_Ratio"] - or_plot["OR_95CI_Lower"],
        ),
        name="Adjusted OR",
    ))
    fig.add_vline(x=1.0, line_dash="dash", line_color="#C0392B")
    fig.update_layout(title="Adjusted Odds Ratios with 95% Confidence Intervals", xaxis_title="Odds Ratio (OR)", height=620)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Table 7: Full Multivariable Logistic Regression Results")
    st.dataframe(t7, use_container_width=True)
    st.download_button("Download Logistic Regression Table (CSV)", t7.to_csv(index=False), "table07_logistic_regression.csv", "text/csv")


# ---------------------------------------------------------------------------
# Page 5: Machine Learning
# ---------------------------------------------------------------------------
elif page.startswith("5."):
    render_hero("Supervised Machine Learning Benchmark", "80:20 stratified split, 5-fold cross-validation, class-imbalance handling, and hyperparameter tuning.")
    t9 = load_table("table09_ml_configuration.csv")
    t10 = load_table("table10_ml_performance.csv")
    t11 = load_table("table11_cross_validation.csv")

    st.subheader("Table 10: Untouched Test-Set Performance (n = 50,736; Threshold = 0.50)")
    st.dataframe(t10, use_container_width=True)

    st.markdown(
        """
        <div class="info-panel">
        <b>Model Comparison Takeaway:</b> <b>XGBoost</b> achieved the highest <b>ROC-AUC (0.8271)</b>, <b>PR-AUC (0.4247)</b>,
        and <b>Recall (0.7949)</b>, whereas <b>Random Forest</b> achieved the highest <b>Accuracy (0.7401)</b>,
        <b>Precision (0.3187)</b>, <b>Specificity (0.7369)</b>, and <b>F1-score (0.4491)</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    melt = t10.melt(id_vars="Model", value_vars=["Test_ROC_AUC", "Test_PR_AUC", "Test_Recall", "Test_Precision", "Test_F1", "Test_Accuracy"],
                    var_name="Metric", value_name="Score")
    fig = px.bar(melt, x="Metric", y="Score", color="Model", barmode="group",
                 color_discrete_sequence=["#247BA0", "#D95F02", "#2A9D8F", "#101B2D"],
                 title="Test-Set Performance Comparison Across Classifiers")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Table 11: Five-Fold Stratified Cross-Validation Results (Mean ± SD)")
    st.dataframe(t11, use_container_width=True)
    st.subheader("Table 9: Model Configurations & Selected Hyperparameters")
    st.dataframe(t9, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 6: Model Evaluation
# ---------------------------------------------------------------------------
elif page.startswith("6."):
    render_hero("Model Evaluation, Calibration & SHAP Explainability", "ROC curves, Precision-Recall curves, confusion matrices, reliability plots, and TreeExplainer SHAP values.")
    t12 = load_table("table12_feature_importance.csv")
    t13 = load_table("table13_model_calibration.csv")

    c1, c2 = st.columns(2)
    with c1:
        st.image(str(FIG_PNG_DIR / "fig10_roc_curves.png"), use_container_width=True)
        st.image(str(FIG_PNG_DIR / "fig12_confusion_matrices.png"), use_container_width=True)
    with c2:
        st.image(str(FIG_PNG_DIR / "fig11_pr_curves.png"), use_container_width=True)
        st.image(str(FIG_PNG_DIR / "fig15_calibration_plots.png"), use_container_width=True)

    st.subheader("Table 13: Probability Calibration & Brier Score Diagnostics")
    st.dataframe(t13, use_container_width=True)

    st.subheader("SHAP Explainability & Multi-Model Feature Importance")
    col_s1, col_s2 = st.columns([1.2, 1.0])
    with col_s1:
        st.image(str(FIG_PNG_DIR / "fig14_shap_summary.png"), use_container_width=True)
    with col_s2:
        st.dataframe(t12.head(15), use_container_width=True, height=420)


# ---------------------------------------------------------------------------
# Page 7: Interactive Prediction
# ---------------------------------------------------------------------------
elif page.startswith("7."):
    render_hero("Interactive Experimental Risk Calculator", "Explore how trained models respond to health indicator profiles. For research demonstration only.")
    st.markdown(
        '<div class="warn-panel">⚠️ <b>Disclaimer:</b> This is an experimental research model, not a medical diagnosis or a substitute for professional medical advice.</div>',
        unsafe_allow_html=True,
    )

    models = load_models()
    model_choice = st.selectbox("Select Trained Model", list(models.keys()), index=0)

    with st.form("pred_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            high_bp = st.selectbox("High Blood Pressure (HighBP)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            high_chol = st.selectbox("High Cholesterol (HighChol)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            chol_check = st.selectbox("Cholesterol Check in 5 Yrs (CholCheck)", [1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            bmi = st.slider("Body Mass Index (BMI, kg/m²)", 12.0, 65.0, 28.0, 0.5)
            smoker = st.selectbox("Smoker >=100 Cigarettes", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            stroke = st.selectbox("History of Stroke", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            heart = st.selectbox("CHD or Heart Attack", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
        with c2:
            phys_act = st.selectbox("Physical Activity (Past 30d)", [1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            fruits = st.selectbox("Daily Fruit (>=1/day)", [1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            veggies = st.selectbox("Daily Vegetables (>=1/day)", [1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            hvy_alc = st.selectbox("Heavy Alcohol Consumption", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            any_hc = st.selectbox("Any Healthcare Coverage", [1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            no_doc = st.selectbox("Skipped Doctor Due to Cost", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            diff_walk = st.selectbox("Difficulty Walking / Stairs", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
        with c3:
            gen_hlth = st.selectbox("General Health (GenHlth)", list(GENHLTH_LABELS.keys()), index=1, format_func=lambda k: f"{k} - {GENHLTH_LABELS[k]}")
            ment_hlth = st.slider("Poor Mental Health Days (0–30)", 0, 30, 0)
            phys_hlth = st.slider("Poor Physical Health Days (0–30)", 0, 30, 0)
            sex = st.selectbox("Biological Sex", [0, 1], format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")
            age = st.selectbox("Age Category", list(AGE_LABELS.keys()), index=6, format_func=lambda k: f"{k} ({AGE_LABELS[k]})")
            edu = st.selectbox("Education Level", list(EDU_LABELS.keys()), index=4, format_func=lambda k: f"{k} - {EDU_LABELS[k]}")
            inc = st.selectbox("Income Level", list(INCOME_LABELS.keys()), index=5, format_func=lambda k: f"{k} - {INCOME_LABELS[k]}")

        submitted = st.form_submit_button("Run Experimental Risk Prediction", use_container_width=True)

    if submitted:
        row_dict = {
            "HighBP": high_bp, "HighChol": high_chol, "CholCheck": chol_check, "BMI": bmi,
            "Smoker": smoker, "Stroke": stroke, "HeartDiseaseorAttack": heart, "PhysActivity": phys_act,
            "Fruits": fruits, "Veggies": veggies, "HvyAlcoholConsump": hvy_alc, "AnyHealthcare": any_hc,
            "NoDocbcCost": no_doc, "GenHlth": gen_hlth, "MentHlth": ment_hlth, "PhysHlth": phys_hlth,
            "DiffWalk": diff_walk, "Sex": sex, "Age": age, "Education": edu, "Income": inc,
        }
        X_in = pd.DataFrame([row_dict])[ALL_FEATURES]
        mdl = models[model_choice]
        prob = float(mdl.predict_proba(X_in)[0, 1])
        pred_cls = "Elevated Risk Profile (Prediabetes/Diabetes Class = 1)" if prob >= 0.50 else "Lower Risk Profile (No Diabetes Class = 0)"

        r1, r2 = st.columns([1, 1.3])
        with r1:
            kpi_card(f"Predicted Probability ({model_choice})", f"{prob * 100:.2f}%", pred_cls)
            st.progress(min(max(prob, 0.0), 1.0))
        with r2:
            if model_choice == "XGBoost":
                explainer = shap.TreeExplainer(mdl)
                sv = explainer.shap_values(X_in)[0]
                contrib = pd.DataFrame({"Feature": ALL_FEATURES, "SHAP_Contribution": sv}).sort_values("SHAP_Contribution", key=np.abs, ascending=False).head(8)
                fig = px.bar(contrib.sort_values("SHAP_Contribution"), x="SHAP_Contribution", y="Feature", orientation="h",
                             color="SHAP_Contribution", color_continuous_scale="RdBu_r", title="Top SHAP Feature Contributions (Log-Odds)")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Select XGBoost to view exact per-patient SHAP TreeExplainer log-odds contributions.")


# ---------------------------------------------------------------------------
# Page 8: Research Report & Downloads
# ---------------------------------------------------------------------------
elif page.startswith("8."):
    render_hero("Research Reports & Reproducible Downloads", "Download the complete academic PDF/DOCX reports, Excel workbook, CSV tables, and 300 DPI figures.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Academic Reports")
        for label, path in [
            ("Download 26-Section Academic Report (PDF)", REPORTS_DIR / "Diabetes_Research_Report_Academic.pdf"),
            ("Download 26-Section Academic Report (DOCX)", REPORTS_DIR / "Diabetes_Research_Report_Academic.docx"),
            ("Download 18-Section Course Report (DOCX)", BASE_DIR / "Diabetes_Research_Report_Final.docx"),
        ]:
            if path.exists():
                st.download_button(label, path.read_bytes(), file_name=path.name, use_container_width=True)
    with c2:
        st.subheader("Data Tables & Excel Workbook")
        xlsx = TABLE_DIR / "Research_Tables.xlsx"
        if xlsx.exists():
            st.download_button("Download All Tables Workbook (Research_Tables.xlsx)", xlsx.read_bytes(), file_name=xlsx.name, use_container_width=True)
        csv_files = sorted(TABLE_DIR.glob("*.csv"))
        sel_csv = st.selectbox("Select Individual CSV Table", [f.name for f in csv_files])
        st.download_button(f"Download {sel_csv}", (TABLE_DIR / sel_csv).read_bytes(), file_name=sel_csv, mime="text/csv", use_container_width=True)

    st.subheader("High-Resolution Figures (300 DPI PNG)")
    pngs = sorted(FIG_PNG_DIR.glob("*.png"))
    sel_png = st.selectbox("Select Figure to Preview & Download", [p.name for p in pngs])
    st.image(str(FIG_PNG_DIR / sel_png), use_container_width=True)
    st.download_button(f"Download {sel_png}", (FIG_PNG_DIR / sel_png).read_bytes(), file_name=sel_png, mime="image/png")


# ---------------------------------------------------------------------------
# Page 9: Methodology & References
# ---------------------------------------------------------------------------
elif page.startswith("9."):
    render_hero("Methodology, Limitations & APA 7th References", "Transparent documentation of data provenance, statistical assumptions, limitations, and scholarly citations.")
    st.markdown(
        """
        ### Dataset Source & Provenance
        - **Source:** CDC Diabetes Health Indicators, UCI Machine Learning Repository (ID: 891, DOI: `10.24432/C53919`), `N = 253,680` observations, 21 predictors, 0 missing values.
        - **Survey Year Provenance:** Local files (`data/dataset.csv`, `data/uci_metadata.json`) do not embed a survey year; upstream curation (Teboul, 2021) attributes the 253,680-record extract to **CDC BRFSS 2015**, whereas earlier local project documentation referenced **2014**.

        ### Methodological Safeguards & Limitations
        1. **Cross-Sectional Design:** Identifies statistical associations and predictive risk indicators, not causal mechanisms.
        2. **Self-Reported Combined Outcome:** `Diabetes_binary = 1` pools self-reported prediabetes and diabetes without HbA1c or fasting glucose verification.
        3. **Unweighted Sample:** Complex BRFSS survey weights (`_LLCPWT`, `_STSTR`, `_PSU`) are absent from the UCI release; findings are unweighted.

        ### References (APA 7th Edition)
        1. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
        2. Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). *Classification and regression trees*. Wadsworth.
        3. Centers for Disease Control and Prevention. (2016). *Behavioral Risk Factor Surveillance System (BRFSS) 2015 survey data and documentation*. https://www.cdc.gov/brfss/annual_data/annual_2015.html
        4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. https://doi.org/10.1145/2939672.2939785
        5. Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied logistic regression* (3rd ed.). John Wiley & Sons.
        6. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30, 4765–4774.
        7. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
        8. Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*, 92–96.
        9. Teboul, A. (2021). *CDC Diabetes Health Indicators* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C53919
        10. Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. https://doi.org/10.1038/s41592-019-0686-2
        """
    )
