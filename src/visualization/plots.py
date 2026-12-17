"""Phase 3C & Phase 6: Publication-Quality Figures (300 DPI PNG + Vector PDF & SVG)."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from config.settings import (
    AGE_LABELS, FIG_PDF_DIR, FIG_PNG_DIR, FIG_SVG_DIR,
    GENHLTH_LABELS, TARGET_COL
)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.family"] = "sans-serif"

NAVY = "#101B2D"
MED_BLUE = "#247BA0"
TEAL = "#2A9D8F"
ORANGE = "#D95F02"
RED = "#C0392B"


def _save_fig(fig, name: str):
    fig.savefig(FIG_PNG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_PDF_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_SVG_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(df, table5_chi, table7_logit, ml_res, shap_res):
    # 1. Study Workflow Diagram
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.axis("off")
    steps = [
        ("1. Data Acquisition\n& Audit", "UCI CDC BRFSS\nN = 253,680\n21 Predictors\n0 Missing Values"),
        ("2. Descriptive &\nInferential Stats", "Chi-Square, Cramer's V\nWelch t & Mann-Whitney\nBH FDR Correction"),
        ("3. Multivariable\nLogistic Regression", "Adjusted ORs (95% CI)\nVIF Multicollinearity\nHosmer-Lemeshow"),
        ("4. Stratified ML\nPipeline (80:20)", "Train n = 202,944\n5-Fold Stratified CV\nLR, DT, RF, XGBoost"),
        ("5. Evaluation &\nExplainability", "Test n = 50,736\nROC/PR-AUC, Brier\nSHAP TreeExplainer"),
    ]
    xs = np.linspace(0.08, 0.92, len(steps))
    for i, (title, body) in enumerate(steps):
        box = mpatches.FancyBboxPatch(
            (xs[i] - 0.085, 0.22), 0.17, 0.56,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            facecolor="#EAF3F8" if i % 2 == 0 else "#F7FAFC",
            edgecolor=NAVY if i in (0, 4) else MED_BLUE,
            linewidth=1.8
        )
        ax.add_patch(box)
        ax.text(xs[i], 0.64, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=NAVY)
        ax.text(xs[i], 0.38, body, ha="center", va="center", fontsize=8.0, color="#172B3A")
        if i < len(steps) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.09, 0.50), xytext=(xs[i] + 0.09, 0.50),
                        arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.2))
    ax.set_title("Figure 1: End-to-End Statistical Analysis and Machine Learning Study Workflow",
                 fontsize=12, fontweight="bold", color=NAVY, pad=10)
    _save_fig(fig, "fig01_study_workflow")

    # 2. Target Class Distribution
    vc = df[TARGET_COL].value_counts().sort_index()
    pct = vc / len(df) * 100
    fig, ax = plt.subplots(figsize=(7, 4.6))
    bars = ax.bar(["No Diabetes (0)", "Prediabetes / Diabetes (1)"], vc.values,
                  color=[MED_BLUE, ORANGE], edgecolor=NAVY, width=0.52)
    for bar, cnt, p in zip(bars, vc.values, pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3000,
                f"{cnt:,}\n({p:.2f}%)", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_ylim(0, max(vc.values) * 1.18)
    ax.set_ylabel("Number of Respondents (n)")
    ax.set_xlabel("Self-Reported Diabetes Status (Diabetes_binary)")
    ax.set_title("Figure 2: Target Class Distribution (N = 253,680; Imbalance Ratio 6.18:1)", fontweight="bold", color=NAVY)
    _save_fig(fig, "fig02_target_distribution")

    # 3. Important Demographic Variables (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    age_vc = df["Age"].value_counts().sort_index()
    axes[0, 0].bar([AGE_LABELS[k] for k in age_vc.index], age_vc.values, color=MED_BLUE, edgecolor=NAVY)
    axes[0, 0].set_title("A. Age Category Distribution (_AGEG5YR)", fontweight="bold")
    axes[0, 0].set_ylabel("Respondents (n)")
    axes[0, 0].tick_params(axis="x", rotation=40)

    sex_ct = pd.crosstab(df["Sex"], df[TARGET_COL], normalize="index") * 100
    axes[0, 1].bar(["Female (0)", "Male (1)"], sex_ct[1].values, color=[MED_BLUE, TEAL], edgecolor=NAVY, width=0.5)
    for i, v in enumerate(sex_ct[1].values):
        axes[0, 1].text(i, v + 0.4, f"{v:.2f}%", ha="center", fontweight="bold")
    axes[0, 1].set_ylim(0, 20)
    axes[0, 1].set_title("B. Diabetes/Prediabetes Prevalence by Sex", fontweight="bold")
    axes[0, 1].set_ylabel("Prevalence (%)")

    edu_ct = pd.crosstab(df["Education"], df[TARGET_COL], normalize="index") * 100
    axes[1, 0].bar([f"L{k}" for k in edu_ct.index], edu_ct[1].values, color=MED_BLUE, edgecolor=NAVY)
    axes[1, 0].set_title("C. Prevalence by Education Level (1=None to 6=College 4+y)", fontweight="bold")
    axes[1, 0].set_ylabel("Prevalence (%)")
    axes[1, 0].set_xlabel("Education Level")

    inc_ct = pd.crosstab(df["Income"], df[TARGET_COL], normalize="index") * 100
    axes[1, 1].bar([f"I{k}" for k in inc_ct.index], inc_ct[1].values, color=TEAL, edgecolor=NAVY)
    axes[1, 1].set_title("D. Prevalence by Income Bracket (1=<$10k to 8>=$75k)", fontweight="bold")
    axes[1, 1].set_ylabel("Prevalence (%)")
    axes[1, 1].set_xlabel("Income Category")

    fig.suptitle("Figure 3: Demographic Profile and Diabetes/Prediabetes Prevalence (N = 253,680)",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.01)
    plt.tight_layout()
    _save_fig(fig, "fig03_demographic_distributions")

    # 4. BMI Comparison by Target Class
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.histplot(data=df, x="BMI", hue=TARGET_COL, bins=40, kde=True, stat="density",
                 common_norm=False, palette=[MED_BLUE, ORANGE], ax=axes[0])
    axes[0].set_xlim(12, 65)
    axes[0].set_xlabel("Body Mass Index (kg/m²)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("A. BMI Density Distribution by Status")
    axes[0].legend(title="Status", labels=["Prediabetes/Diabetes (1)", "No Diabetes (0)"])

    sns.boxplot(data=df, x=TARGET_COL, y="BMI", palette=[MED_BLUE, ORANGE], ax=axes[1])
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["No Diabetes (0)", "Prediabetes/Diabetes (1)"])
    axes[1].set_xlabel("Diabetes Status")
    axes[1].set_ylabel("Body Mass Index (kg/m²)")
    axes[1].set_title("B. BMI Boxplot Comparison (Cohen's d = 0.6414)")
    fig.suptitle("Figure 4: Body Mass Index (BMI) Comparison by Diabetes Status", fontsize=12.5, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    _save_fig(fig, "fig04_bmi_comparison")

    # 5. General Health Comparison
    gen_ct = pd.crosstab(df["GenHlth"], df[TARGET_COL], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    labels = [f"{k} - {GENHLTH_LABELS[k]}" for k in gen_ct.index]
    bars = ax.bar(labels, gen_ct[1].values, color=sns.color_palette("YlOrRd", len(labels)), edgecolor=NAVY)
    for bar, v in zip(bars, gen_ct[1].values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{v:.2f}%", ha="center", fontweight="bold")
    ax.set_ylim(0, 44)
    ax.set_ylabel("Prediabetes / Diabetes Prevalence (%)")
    ax.set_xlabel("Self-Rated General Health (GenHlth)")
    ax.set_title("Figure 5: Prediabetes/Diabetes Prevalence by Self-Rated General Health (Cramer's V = 0.2993)",
                 fontweight="bold", color=NAVY)
    _save_fig(fig, "fig05_genhlth_comparison")

    # 6. Clinical & Lifestyle Comparisons (HighBP, HighChol, PhysActivity, Smoker, PhysHlth, MentHlth)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    bin_panels = [
        ("HighBP", {0: "No High BP", 1: "High BP"}, "A. High Blood Pressure", axes[0, 0]),
        ("HighChol", {0: "No High Chol", 1: "High Chol"}, "B. High Cholesterol", axes[0, 1]),
        ("PhysActivity", {0: "Inactive", 1: "Active"}, "C. Physical Activity (30d)", axes[0, 2]),
        ("Smoker", {0: "Non-Smoker", 1: "Smoker (>=100)"}, "D. Lifetime Smoking", axes[1, 0]),
    ]
    for col, lmap, title, ax in bin_panels:
        ct = pd.crosstab(df[col], df[TARGET_COL], normalize="index") * 100
        bars = ax.bar([lmap[k] for k in ct.index], ct[1].values, color=[MED_BLUE, ORANGE], edgecolor=NAVY, width=0.5)
        for b, v in zip(bars, ct[1].values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{v:.2f}%", ha="center", fontweight="bold")
        ax.set_ylim(0, max(ct[1].values) * 1.22)
        ax.set_ylabel("Prevalence (%)")
        ax.set_title(title, fontweight="bold")

    sns.boxplot(data=df, x=TARGET_COL, y="PhysHlth", palette=[MED_BLUE, TEAL], ax=axes[1, 1], showfliers=False)
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_xticklabels(["No Diabetes", "Prediab/Diab"])
    axes[1, 1].set_ylabel("Unhealthy Days (0-30)")
    axes[1, 1].set_title("E. Poor Physical Health Days (d = 0.5022)", fontweight="bold")

    sns.boxplot(data=df, x=TARGET_COL, y="MentHlth", palette=[MED_BLUE, TEAL], ax=axes[1, 2], showfliers=False)
    axes[1, 2].set_xticks([0, 1])
    axes[1, 2].set_xticklabels(["No Diabetes", "Prediab/Diab"])
    axes[1, 2].set_ylabel("Unhealthy Days (0-30)")
    axes[1, 2].set_title("F. Poor Mental Health Days (d = 0.2006)", fontweight="bold")

    fig.suptitle("Figure 6: Clinical, Lifestyle, and Health-Day Comparisons by Diabetes Status",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.01)
    plt.tight_layout()
    _save_fig(fig, "fig06_clinical_lifestyle_comparisons")

    # 7. Chi-Square / Cramer's V Findings
    chi_plot = table5_chi.sort_values("Cramers_V", ascending=True)
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    colors = [ORANGE if v >= 0.20 else (MED_BLUE if v >= 0.10 else "#7F8C8D") for v in chi_plot["Cramers_V"]]
    ax.barh(chi_plot["Variable"], chi_plot["Cramers_V"], color=colors, edgecolor=NAVY)
    for i, v in enumerate(chi_plot["Cramers_V"]):
        ax.text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max(chi_plot["Cramers_V"]) * 1.15)
    ax.set_xlabel("Cramer's V Effect Size")
    ax.set_title("Figure 7: Bivariate Association Strength (Cramer's V; All FDR q < 0.0001)",
                 fontweight="bold", color=NAVY)
    _save_fig(fig, "fig07_chi_square_cramers_v")

    # 8. Logistic Regression Odds Ratio Forest Plot
    or_df = table7_logit[table7_logit["Variable"] != "const"].sort_values("Odds_Ratio", ascending=True)
    fig, ax = plt.subplots(figsize=(9.0, 7.2))
    y_pos = np.arange(len(or_df))
    xerr_low = or_df["Odds_Ratio"] - or_df["OR_95CI_Lower"]
    xerr_high = or_df["OR_95CI_Upper"] - or_df["Odds_Ratio"]
    pt_colors = [ORANGE if o > 1.0 and s else (TEAL if o < 1.0 and s else "#7F8C8D")
                 for o, s in zip(or_df["Odds_Ratio"], or_df["Significant_0_05"])]
    ax.errorbar(or_df["Odds_Ratio"], y_pos, xerr=[xerr_low, xerr_high], fmt="none", ecolor=NAVY, elinewidth=1.4, capsize=3)
    ax.scatter(or_df["Odds_Ratio"], y_pos, color=pt_colors, s=55, zorder=3)
    ax.axvline(1.0, color=RED, linestyle="--", linewidth=1.3, label="Null Effect (OR = 1.0)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(or_df["Variable"])
    ax.set_xlabel("Adjusted Odds Ratio (95% Confidence Interval)")
    ax.set_title("Figure 8: Multivariable Logistic Regression Odds Ratio Forest Plot (N = 253,680)",
                 fontweight="bold", color=NAVY)
    ax.legend(loc="lower right")
    _save_fig(fig, "fig08_odds_ratio_forest")

    # 9. Correlation Matrix
    corr = df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(13.5, 10.5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                linewidths=0.4, annot_kws={"size": 7.5}, ax=ax)
    ax.set_title("Figure 9: Spearman Rank Correlation Matrix Across All 22 Study Variables",
                 fontweight="bold", color=NAVY)
    _save_fig(fig, "fig09_correlation_matrix")

    # 10. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    pal = [MED_BLUE, ORANGE, TEAL, RED]
    for (name, (fpr, tpr, auc)), col in zip(ml_res["roc_data"].items(), pal):
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", linewidth=2.2, color=col)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Random Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.set_title("Figure 10: ROC Curves Comparison on Untouched Test Set (n = 50,736)", fontweight="bold", color=NAVY)
    ax.legend(loc="lower right")
    _save_fig(fig, "fig10_roc_curves")

    # 11. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    for (name, (rec_c, prec_c, pr_auc)), col in zip(ml_res["pr_data"].items(), pal):
        ax.plot(rec_c, prec_c, label=f"{name} (PR-AUC = {pr_auc:.4f})", linewidth=2.2, color=col)
    baseline = float(ml_res["y_test"].mean())
    ax.axhline(baseline, color="black", linestyle="--", linewidth=1.0, label=f"No-Skill Baseline ({baseline:.4f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.set_title("Figure 11: Precision-Recall Curves on Untouched Test Set (n = 50,736)", fontweight="bold", color=NAVY)
    ax.legend(loc="upper right")
    _save_fig(fig, "fig11_pr_curves")

    # 12. Confusion Matrices
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8))
    for ax, (name, cm) in zip(axes.ravel(), ml_res["cm_data"].items()):
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        ax.set_title(f"{name}", fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    fig.suptitle("Figure 12: Confusion Matrices on Untouched Test Set (n = 50,736; Threshold = 0.50)",
                 fontsize=12.5, fontweight="bold", color=NAVY, y=1.01)
    plt.tight_layout()
    _save_fig(fig, "fig12_confusion_matrices")

    # 13. Feature Importance Comparison
    imp_df = ml_res["table12_feat_imp"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2))
    top_xgb = imp_df.sort_values("XGB_Importance", ascending=True).tail(12)
    axes[0].barh(top_xgb["Feature"], top_xgb["XGB_Importance"], color=RED)
    axes[0].set_title("A. XGBoost Gain Importance", fontweight="bold")

    top_rf = imp_df.sort_values("RF_Importance", ascending=True).tail(12)
    axes[1].barh(top_rf["Feature"], top_rf["RF_Importance"], color=TEAL)
    axes[1].set_title("B. Random Forest Gini Importance", fontweight="bold")

    top_lr = imp_df.sort_values("LR_Abs_Std_Coef", ascending=True).tail(12)
    axes[2].barh(top_lr["Feature"], top_lr["LR_Abs_Std_Coef"], color=MED_BLUE)
    axes[2].set_title("C. Logistic Regression |Std. Coef|", fontweight="bold")

    fig.suptitle("Figure 13: Top 12 Predictor Importances Across Modeling Paradigms",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    _save_fig(fig, "fig13_feature_importance")

    # 14. SHAP Summary Plot
    fig = plt.figure(figsize=(9.5, 6.8))
    shap.summary_plot(shap_res["shap_values"], shap_res["X_sample"], max_display=15, show=False)
    plt.title("Figure 14: SHAP Summary Beeswarm Plot (XGBoost; Test Subsample n = 2,000)",
              fontweight="bold", color=NAVY, pad=12)
    _save_fig(fig, "fig14_shap_summary")

    # 15. Calibration Plots
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    for (name, (prob_pred, prob_true, brier)), col in zip(ml_res["calib_curves"].items(), pal):
        ax.plot(prob_pred, prob_true, marker="o", linewidth=2.0, color=col, label=f"{name} (Brier = {brier:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.set_title("Figure 15: Probability Calibration (Reliability) Curves on Test Set",
                 fontweight="bold", color=NAVY)
    ax.legend(loc="upper left")
    _save_fig(fig, "fig15_calibration_plots")


def generate_nested_cv_figures(nested_fold_df: pd.DataFrame, nested_summary_df: pd.DataFrame):
    """Generate 4 publication-quality Nested 5x5 Stratified CV figures (PNG 300 DPI, PDF, SVG)."""
    if nested_fold_df.empty or nested_summary_df.empty:
        return

    models = nested_summary_df["Model"].tolist()
    pal = [MED_BLUE, ORANGE, TEAL, RED]

    # 16. Nested CV ROC-AUC Comparison (Mean ± SD + individual fold markers)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    means = nested_summary_df["ROC_AUC_Mean"].values
    sds = nested_summary_df["ROC_AUC_SD"].values
    x = np.arange(len(models))
    bars = ax.bar(x, means, yerr=sds, capsize=6, color=pal, edgecolor=NAVY, width=0.52, alpha=0.88)
    for i, mname in enumerate(models):
        f_vals = nested_fold_df.loc[nested_fold_df["Model"] == mname, "ROC_AUC"].values
        ax.scatter(np.full_like(f_vals, x[i]), f_vals, color=NAVY, zorder=4, s=28, alpha=0.85,
                   label="Outer Fold Score" if i == 0 else "")
        ax.text(x[i], means[i] + sds[i] + 0.0025, f"{means[i]:.4f} ± {sds[i]:.4f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.78, max(means + sds) + 0.018)
    ax.set_ylabel("Outer-Fold ROC-AUC")
    ax.set_title("Figure 16: Nested 5x5 Stratified CV ROC-AUC Comparison (Mean ± SD)", fontweight="bold", color=NAVY)
    ax.legend(loc="lower right")
    _save_fig(fig, "fig16_nested_cv_roc_auc")

    # 17. Nested CV PR-AUC Comparison (Mean ± SD + individual fold markers)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    pr_means = nested_summary_df["PR_AUC_Mean"].values
    pr_sds = nested_summary_df["PR_AUC_SD"].values
    ax.bar(x, pr_means, yerr=pr_sds, capsize=6, color=pal, edgecolor=NAVY, width=0.52, alpha=0.88)
    for i, mname in enumerate(models):
        f_vals = nested_fold_df.loc[nested_fold_df["Model"] == mname, "PR_AUC"].values
        ax.scatter(np.full_like(f_vals, x[i]), f_vals, color=NAVY, zorder=4, s=28, alpha=0.85,
                   label="Outer Fold Score" if i == 0 else "")
        ax.text(x[i], pr_means[i] + pr_sds[i] + 0.003, f"{pr_means[i]:.4f} ± {pr_sds[i]:.4f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.34, max(pr_means + pr_sds) + 0.025)
    ax.set_ylabel("Outer-Fold PR-AUC (Average Precision)")
    ax.set_title("Figure 17: Nested 5x5 Stratified CV PR-AUC Comparison (Mean ± SD)", fontweight="bold", color=NAVY)
    ax.legend(loc="lower right")
    _save_fig(fig, "fig17_nested_cv_pr_auc")

    # 18. Multi-Metric Nested CV Comparison with Mean & SD Error Bars
    metrics = ["ROC_AUC", "PR_AUC", "Recall", "Specificity", "Precision", "F1_Score", "Accuracy"]
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    width = 0.19
    xm = np.arange(len(metrics))
    for i, (mname, col) in enumerate(zip(models, pal)):
        row = nested_summary_df[nested_summary_df["Model"] == mname].iloc[0]
        m_vals = [row[f"{m}_Mean"] for m in metrics]
        s_vals = [row[f"{m}_SD"] for m in metrics]
        ax.bar(xm + (i - 1.5) * width, m_vals, width=width, yerr=s_vals, capsize=3,
               label=mname, color=col, edgecolor=NAVY, alpha=0.9)
    ax.set_xticks(xm)
    ax.set_xticklabels([m.replace("_", " ") for m in metrics])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Outer-Fold Score (Mean ± SD)")
    ax.set_title("Figure 18: Nested 5x5 Stratified CV Multi-Metric Comparison (Mean ± SD)", fontweight="bold", color=NAVY)
    ax.legend(title="Model", loc="upper right")
    _save_fig(fig, "fig18_nested_cv_summary_errbars")

    # 19. Fold-Wise Performance Across Outer Folds (1-5)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, metric, title in zip(
        axes,
        ["ROC_AUC", "PR_AUC", "F1_Score"],
        ["A. Outer-Fold ROC-AUC", "B. Outer-Fold PR-AUC", "C. Outer-Fold F1-Score"]
    ):
        for mname, col in zip(models, pal):
            sub = nested_fold_df[nested_fold_df["Model"] == mname].sort_values("Outer_Fold")
            ax.plot(sub["Outer_Fold"], sub[metric], marker="o", linewidth=2.0, label=mname, color=col)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlabel("Outer CV Fold")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="best", fontsize=8.0)
    fig.suptitle("Figure 19: Fold-Wise Generalization Stability Across 5 Outer Stratified Folds",
                 fontsize=12.5, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    _save_fig(fig, "fig19_nested_cv_fold_performance")
