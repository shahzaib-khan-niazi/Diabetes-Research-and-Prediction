"""
Complete Statistical Analysis and Machine Learning Pipeline
CDC Diabetes Health Indicators (BRFSS 2014, UCI ID: 891)
"""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor
from xgboost import XGBClassifier

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "dataset.csv")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")
TAB_DIR = os.path.join(BASE_DIR, "outputs", "tables")
RES_DIR = os.path.join(BASE_DIR, "outputs", "model_results")
MOD_DIR = os.path.join(BASE_DIR, "models")

for d in [FIG_DIR, TAB_DIR, RES_DIR, MOD_DIR]:
    os.makedirs(d, exist_ok=True)

# Plot style
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"

AGE_LABELS = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44",
    6: "45-49", 7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69",
    11: "70-74", 12: "75-79", 13: "80+"
}
GENHLTH_LABELS = {1: "Excellent", 2: "Very Good", 3: "Good", 4: "Fair", 5: "Poor"}
EDU_LABELS = {
    1: "Never attended/K", 2: "Grades 1-8", 3: "Grades 9-11",
    4: "High school/GED", 5: "Some college", 6: "College 4+ yrs"
}
INCOME_LABELS = {
    1: "<$10k", 2: "$10k-<$15k", 3: "$15k-<$20k", 4: "$20k-<$25k",
    5: "$25k-<$35k", 6: "$35k-<$50k", 7: "$50k-<$75k", 8: ">=$75k"
}

BINARY_VARS = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"
]
ORDINAL_VARS = ["GenHlth", "Age", "Education", "Income"]
NUMERICAL_VARS = ["BMI", "MentHlth", "PhysHlth"]
CATEGORICAL_VARS = BINARY_VARS + ORDINAL_VARS


def main():
    print("=" * 70)
    print("1. DATA LOADING & UNDERSTANDING")
    print("=" * 70)
    df = pd.read_csv(DATA_PATH)
    n_rows, n_cols = df.shape
    missing_total = int(df.isnull().sum().sum())
    n_duplicates = int(df.duplicated().sum())
    target_counts = df["Diabetes_binary"].value_counts().sort_index()
    target_pct = (target_counts / n_rows * 100).round(2)
    imbalance_ratio = float(target_counts[0] / target_counts[1])

    data_summary = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_features": n_cols - 1,
        "missing_total": missing_total,
        "n_duplicates": n_duplicates,
        "duplicate_pct": round(n_duplicates / n_rows * 100, 2),
        "target_no_diabetes": int(target_counts[0]),
        "target_diabetes_prediabetes": int(target_counts[1]),
        "pct_no_diabetes": float(target_pct[0]),
        "pct_diabetes_prediabetes": float(target_pct[1]),
        "imbalance_ratio": round(imbalance_ratio, 2),
    }
    with open(os.path.join(RES_DIR, "data_summary.json"), "w") as f:
        json.dump(data_summary, f, indent=2)
    print("Data summary:", data_summary)

    # ------------------------------------------------------------------
    # 2. DESCRIPTIVE STATISTICS
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("2. DESCRIPTIVE STATISTICS")
    print("=" * 70)

    # Numerical summary (overall and by target)
    num_rows = []
    for col in NUMERICAL_VARS:
        for grp, label in [(df[col], "Overall"),
                           (df.loc[df["Diabetes_binary"] == 0, col], "No Diabetes (0)"),
                           (df.loc[df["Diabetes_binary"] == 1, col], "Prediabetes/Diabetes (1)")]:
            q1 = grp.quantile(0.25)
            q3 = grp.quantile(0.75)
            num_rows.append({
                "Variable": col,
                "Group": label,
                "N": int(len(grp)),
                "Mean": round(float(grp.mean()), 2),
                "SD": round(float(grp.std()), 2),
                "Median": round(float(grp.median()), 2),
                "Q1": round(float(q1), 2),
                "Q3": round(float(q3), 2),
                "IQR": round(float(q3 - q1), 2),
                "Min": round(float(grp.min()), 2),
                "Max": round(float(grp.max()), 2),
                "Skewness": round(float(grp.skew()), 2),
            })
    num_desc_df = pd.DataFrame(num_rows)
    num_desc_df.to_csv(os.path.join(TAB_DIR, "numerical_descriptive_stats.csv"), index=False)
    print("Saved numerical_descriptive_stats.csv")

    # Categorical summary (frequency, %, and diabetes prevalence per category)
    cat_rows = []
    for col in ["Diabetes_binary"] + CATEGORICAL_VARS:
        vc = df[col].value_counts().sort_index()
        for val, cnt in vc.items():
            pct = cnt / n_rows * 100
            if col != "Diabetes_binary":
                diab_rate = df.loc[df[col] == val, "Diabetes_binary"].mean() * 100
            else:
                diab_rate = np.nan
            cat_rows.append({
                "Variable": col,
                "Category": int(val),
                "Frequency": int(cnt),
                "Percentage": round(float(pct), 2),
                "Diabetes_Prevalence_Pct": round(float(diab_rate), 2) if not np.isnan(diab_rate) else None,
            })
    cat_desc_df = pd.DataFrame(cat_rows)
    cat_desc_df.to_csv(os.path.join(TAB_DIR, "categorical_descriptive_stats.csv"), index=False)
    print("Saved categorical_descriptive_stats.csv")

    # ------------------------------------------------------------------
    # 3. EXPLORATORY VISUALIZATIONS
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("3. GENERATING EXPLORATORY VISUALIZATIONS")
    print("=" * 70)

    # Fig 1: Diabetes Distribution
    fig, ax = plt.subplots(figsize=(7, 4.8))
    bars = ax.bar(
        ["No Diabetes (0)", "Prediabetes / Diabetes (1)"],
        [target_counts[0], target_counts[1]],
        color=["#2b7bba", "#d95f02"],
        edgecolor="black",
        width=0.55
    )
    for bar, cnt, pct in zip(bars, target_counts.values, target_pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3000,
                f"{cnt:,}\n({pct:.2f}%)", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, max(target_counts.values) * 1.16)
    ax.set_ylabel("Number of Respondents")
    ax.set_title("Distribution of Diabetes Status (CDC BRFSS 2014, N = 253,680)")
    fig.savefig(os.path.join(FIG_DIR, "fig1_diabetes_distribution.png"))
    plt.close(fig)

    # Fig 2: Age Distribution
    age_vc = df["Age"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([AGE_LABELS[k] for k in age_vc.index], age_vc.values, color="#3b8bc2", edgecolor="black")
    ax.set_xlabel("Age Group (Years)")
    ax.set_ylabel("Number of Respondents")
    ax.set_title("Age Distribution of Survey Respondents")
    plt.xticks(rotation=35, ha="right")
    fig.savefig(os.path.join(FIG_DIR, "fig2_age_distribution.png"))
    plt.close(fig)

    # Fig 3: BMI Distribution by Diabetes Status
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.histplot(data=df, x="BMI", hue="Diabetes_binary", bins=40, kde=True,
                 stat="density", common_norm=False, palette=["#2b7bba", "#d95f02"], ax=axes[0])
    axes[0].set_xlim(12, 65)
    axes[0].set_title("BMI Density Distribution by Diabetes Status")
    axes[0].legend(title="Status", labels=["Prediabetes/Diabetes (1)", "No Diabetes (0)"])

    sns.boxplot(data=df, x="Diabetes_binary", y="BMI", palette=["#2b7bba", "#d95f02"], ax=axes[1])
    axes[1].set_xticklabels(["No Diabetes (0)", "Prediabetes/Diabetes (1)"])
    axes[1].set_xlabel("Diabetes Status")
    axes[1].set_title("BMI Boxplot by Diabetes Status")
    fig.savefig(os.path.join(FIG_DIR, "fig3_bmi_distribution.png"))
    plt.close(fig)

    # Fig 4: Diabetes Status by Age
    age_ct = pd.crosstab(df["Age"], df["Diabetes_binary"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot([AGE_LABELS[k] for k in age_ct.index], age_ct[1].values, marker="o", linewidth=2.5, color="#d95f02")
    for x_i, y_v in enumerate(age_ct[1].values):
        ax.text(x_i, y_v + 0.6, f"{y_v:.1f}%", ha="center", fontsize=8.5)
    ax.set_ylim(0, max(age_ct[1].values) * 1.18)
    ax.set_xlabel("Age Group (Years)")
    ax.set_ylabel("Prediabetes / Diabetes Prevalence (%)")
    ax.set_title("Diabetes/Prediabetes Prevalence Across Age Groups")
    plt.xticks(rotation=35, ha="right")
    fig.savefig(os.path.join(FIG_DIR, "fig4_diabetes_by_age.png"))
    plt.close(fig)

    # Helper for binary factor prevalence bar plots
    def plot_binary_prevalence(col, labels_map, title, filename):
        ct = pd.crosstab(df[col], df["Diabetes_binary"], normalize="index") * 100
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        x_labels = [labels_map[k] for k in ct.index]
        bars = ax.bar(x_labels, ct[1].values, color=["#4c92c3", "#d95f02"], edgecolor="black", width=0.5)
        for bar, val in zip(bars, ct[1].values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{val:.2f}%", ha="center", va="bottom", fontweight="bold")
        ax.set_ylim(0, max(ct[1].values) * 1.2)
        ax.set_ylabel("Prediabetes / Diabetes Prevalence (%)")
        ax.set_title(title)
        fig.savefig(os.path.join(FIG_DIR, filename))
        plt.close(fig)

    plot_binary_prevalence("Sex", {0: "Female (0)", 1: "Male (1)"},
                           "Diabetes/Prediabetes Prevalence by Sex", "fig5_diabetes_by_sex.png")
    plot_binary_prevalence("HighBP", {0: "No High BP (0)", 1: "High BP (1)"},
                           "Diabetes/Prediabetes Prevalence by High Blood Pressure", "fig6_diabetes_by_highbp.png")
    plot_binary_prevalence("HighChol", {0: "No High Cholesterol (0)", 1: "High Cholesterol (1)"},
                           "Diabetes/Prediabetes Prevalence by High Cholesterol", "fig7_diabetes_by_highchol.png")
    plot_binary_prevalence("PhysActivity", {0: "No Physical Activity (0)", 1: "Physical Activity (1)"},
                           "Diabetes/Prediabetes Prevalence by Physical Activity", "fig8_diabetes_by_physactivity.png")

    # Fig 9: Correlation Heatmap
    corr = df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                linewidths=0.4, annot_kws={"size": 7.5}, ax=ax)
    ax.set_title("Spearman Correlation Heatmap of All Variables (N = 253,680)")
    fig.savefig(os.path.join(FIG_DIR, "fig9_correlation_heatmap.png"))
    plt.close(fig)
    print("Saved exploratory figures 1-9.")

    # ------------------------------------------------------------------
    # 4. INFERENTIAL STATISTICS
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("4. INFERENTIAL STATISTICS")
    print("=" * 70)

    # 4a. Chi-square tests + Cramer's V
    chi_rows = []
    for col in CATEGORICAL_VARS:
        ct = pd.crosstab(df[col], df["Diabetes_binary"])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        min_dim = min(ct.shape) - 1
        cramers_v = np.sqrt(chi2 / (n_rows * min_dim))
        chi_rows.append({
            "Variable": col,
            "Chi2_Statistic": round(float(chi2), 2),
            "df": int(dof),
            "p_value": float(p_val),
            "Cramers_V": round(float(cramers_v), 4),
            "Significant_0_05": bool(p_val < 0.05),
        })
    chi_df = pd.DataFrame(chi_rows).sort_values("Cramers_V", ascending=False)
    chi_df.to_csv(os.path.join(TAB_DIR, "chi_square_results.csv"), index=False)
    print("Saved chi_square_results.csv")

    # 4b. Independent Samples t-test (Welch) & Mann-Whitney U + Effect sizes
    num_test_rows = []
    for col in NUMERICAL_VARS:
        g0 = df.loc[df["Diabetes_binary"] == 0, col]
        g1 = df.loc[df["Diabetes_binary"] == 1, col]
        t_stat, t_p = stats.ttest_ind(g1, g0, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(g1, g0, alternative="two-sided")

        # Cohen's d (pooled SD)
        n0, n1 = len(g0), len(g1)
        s_pooled = np.sqrt(((n0 - 1) * g0.var(ddof=1) + (n1 - 1) * g1.var(ddof=1)) / (n0 + n1 - 2))
        cohens_d = (g1.mean() - g0.mean()) / s_pooled

        # Rank-biserial correlation from U: r = 1 - (2*U)/(n0*n1) (or (2*U)/(n0*n1) - 1)
        rank_biserial = (2.0 * u_stat) / (n0 * n1) - 1.0

        num_test_rows.append({
            "Variable": col,
            "Mean_NoDiab": round(float(g0.mean()), 2),
            "Mean_Diab": round(float(g1.mean()), 2),
            "Welch_t": round(float(t_stat), 2),
            "t_p_value": float(t_p),
            "Cohens_d": round(float(cohens_d), 4),
            "Median_NoDiab": round(float(g0.median()), 2),
            "Median_Diab": round(float(g1.median()), 2),
            "MannWhitney_U": float(u_stat),
            "U_p_value": float(u_p),
            "Rank_Biserial_r": round(float(rank_biserial), 4),
        })
    num_test_df = pd.DataFrame(num_test_rows)
    num_test_df.to_csv(os.path.join(TAB_DIR, "numerical_tests_results.csv"), index=False)
    print("Saved numerical_tests_results.csv")

    # 4c. Multivariable Binary Logistic Regression (statsmodels)
    X_all = df.drop(columns=["Diabetes_binary"])
    y_all = df["Diabetes_binary"]
    X_sm = sm.add_constant(X_all)
    logit_model = sm.Logit(y_all, X_sm).fit(disp=False)

    # VIF calculation
    vif_data = {
        X_all.columns[i]: round(float(variance_inflation_factor(X_sm.values, i + 1)), 3)
        for i in range(len(X_all.columns))
    }

    conf = logit_model.conf_int()
    logit_rows = []
    for feat in X_sm.columns:
        coef = float(logit_model.params[feat])
        se = float(logit_model.bse[feat])
        z_val = float(logit_model.tvalues[feat])
        p_val = float(logit_model.pvalues[feat])
        or_val = float(np.exp(coef))
        ci_low = float(np.exp(conf.loc[feat, 0]))
        ci_high = float(np.exp(conf.loc[feat, 1]))
        logit_rows.append({
            "Variable": feat,
            "Coefficient": round(coef, 4),
            "Std_Error": round(se, 4),
            "z_value": round(z_val, 2),
            "p_value": p_val,
            "Odds_Ratio": round(or_val, 4),
            "OR_95CI_Lower": round(ci_low, 4),
            "OR_95CI_Upper": round(ci_high, 4),
            "VIF": vif_data.get(feat, None),
            "Significant_0_05": bool(p_val < 0.05),
        })
    logit_df = pd.DataFrame(logit_rows)
    logit_df.to_csv(os.path.join(TAB_DIR, "logistic_regression_results.csv"), index=False)

    logit_fit = {
        "n_obs": int(logit_model.nobs),
        "log_likelihood": round(float(logit_model.llf), 2),
        "ll_null": round(float(logit_model.llnull), 2),
        "llr_chi2": round(float(logit_model.llr), 2),
        "llr_pvalue": float(logit_model.llr_pvalue),
        "pseudo_r2_mcfadden": round(float(logit_model.prsquared), 4),
        "aic": round(float(logit_model.aic), 2),
        "bic": round(float(logit_model.bic), 2),
        "max_vif": max(vif_data.values()),
    }
    with open(os.path.join(RES_DIR, "logistic_regression_fit.json"), "w") as f:
        json.dump(logit_fit, f, indent=2)
    print("Saved logistic_regression_results.csv and logistic_regression_fit.json")
    print("Logit fit:", logit_fit)

    # ------------------------------------------------------------------
    # 5. MACHINE LEARNING PIPELINE
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("5. MACHINE LEARNING PIPELINE (80:20 STRATIFIED SPLIT)")
    print("=" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=42
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train positive rate: {y_train.mean()*100:.2f}%, Test positive rate: {y_test.mean()*100:.2f}%")

    neg_train = int((y_train == 0).sum())
    pos_train = int((y_train == 1).sum())
    scale_pos_wt = neg_train / pos_train

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Logistic Regression (with StandardScaler + class_weight='balanced')
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    ])
    lr_search = RandomizedSearchCV(
        lr_pipe,
        param_distributions={"clf__C": [0.01, 0.1, 1.0, 10.0]},
        n_iter=4, scoring="roc_auc", cv=cv, n_jobs=-1, random_state=42
    )
    lr_search.fit(X_train, y_train)
    best_lr = lr_search.best_estimator_
    print("LR best params:", lr_search.best_params_, "CV ROC-AUC:", round(lr_search.best_score_, 4))

    # 2. Decision Tree (class_weight='balanced')
    dt_clf = DecisionTreeClassifier(class_weight="balanced", random_state=42)
    dt_search = RandomizedSearchCV(
        dt_clf,
        param_distributions={
            "max_depth": [5, 7, 10, 12],
            "min_samples_leaf": [20, 50, 100],
            "min_samples_split": [50, 100, 200]
        },
        n_iter=8, scoring="roc_auc", cv=cv, n_jobs=-1, random_state=42
    )
    dt_search.fit(X_train, y_train)
    best_dt = dt_search.best_estimator_
    print("DT best params:", dt_search.best_params_, "CV ROC-AUC:", round(dt_search.best_score_, 4))

    # 3. Random Forest (class_weight='balanced')
    rf_clf = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=42)
    rf_search = RandomizedSearchCV(
        rf_clf,
        param_distributions={
            "n_estimators": [100, 150],
            "max_depth": [10, 14, 18],
            "min_samples_leaf": [20, 50]
        },
        n_iter=6, scoring="roc_auc", cv=3, n_jobs=-1, random_state=42
    )
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_
    print("RF best params:", rf_search.best_params_, "CV ROC-AUC:", round(rf_search.best_score_, 4))

    # 4. XGBoost (scale_pos_weight on training data)
    xgb_clf = XGBClassifier(
        scale_pos_weight=scale_pos_wt,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42
    )
    xgb_search = RandomizedSearchCV(
        xgb_clf,
        param_distributions={
            "n_estimators": [100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0]
        },
        n_iter=8, scoring="roc_auc", cv=cv, n_jobs=-1, random_state=42
    )
    xgb_search.fit(X_train, y_train)
    best_xgb = xgb_search.best_estimator_
    print("XGB best params:", xgb_search.best_params_, "CV ROC-AUC:", round(xgb_search.best_score_, 4))

    models = {
        "Logistic Regression": best_lr,
        "Decision Tree": best_dt,
        "Random Forest": best_rf,
        "XGBoost": best_xgb,
    }
    cv_scores = {
        "Logistic Regression": round(float(lr_search.best_score_), 4),
        "Decision Tree": round(float(dt_search.best_score_), 4),
        "Random Forest": round(float(rf_search.best_score_), 4),
        "XGBoost": round(float(xgb_search.best_score_), 4),
    }

    # Save trained models
    for name, mdl in models.items():
        fname = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(mdl, os.path.join(MOD_DIR, fname))

    # ------------------------------------------------------------------
    # 6. MODEL EVALUATION ON UNTOUCHED TEST SET (threshold = 0.50)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("6. TEST SET EVALUATION (THRESHOLD = 0.50)")
    print("=" * 70)

    eval_rows = []
    roc_data = {}
    cm_data = {}
    reports_txt = []

    for name, mdl in models.items():
        y_prob = mdl.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        eval_rows.append({
            "Model": name,
            "CV_ROC_AUC": cv_scores[name],
            "Test_Accuracy": round(float(acc), 4),
            "Test_Precision": round(float(prec), 4),
            "Test_Recall": round(float(rec), 4),
            "Test_F1": round(float(f1), 4),
            "Test_ROC_AUC": round(float(auc), 4),
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1]),
        })
        roc_data[name] = (fpr, tpr, auc)
        cm_data[name] = cm

        rep = classification_report(y_test, y_pred, target_names=["No Diabetes (0)", "Prediabetes/Diabetes (1)"])
        reports_txt.append(f"=== {name} ===\n{rep}\n")
        print(f"{name}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, AUC={auc:.4f}")

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(os.path.join(RES_DIR, "model_comparison.csv"), index=False)
    with open(os.path.join(RES_DIR, "classification_reports.txt"), "w") as f:
        f.write("\n".join(reports_txt))

    # Fig 10: ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for (name, (fpr, tpr, auc)), col in zip(roc_data.items(), colors):
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", linewidth=2, color=col)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.set_title("ROC Curves Comparison on Untouched Test Set (n = 50,736)")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(FIG_DIR, "fig10_roc_curves.png"))
    plt.close(fig)

    # Fig 11: Confusion Matrices (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, cm) in zip(axes.ravel(), cm_data.items()):
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        ax.set_title(f"{name} Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig11_confusion_matrices.png"))
    plt.close(fig)

    # Fig 12: Model Comparison Bar Chart
    metrics_melt = eval_df.melt(
        id_vars="Model",
        value_vars=["Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1", "Test_ROC_AUC"],
        var_name="Metric",
        value_name="Score"
    )
    metrics_melt["Metric"] = metrics_melt["Metric"].str.replace("Test_", "")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=metrics_melt, x="Metric", y="Score", hue="Model", palette="Set2", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Model Performance Comparison on Test Set (Threshold = 0.50)")
    ax.legend(title="Model", loc="upper right")
    fig.savefig(os.path.join(FIG_DIR, "fig12_model_comparison.png"))
    plt.close(fig)

    # Fig 13: Feature Importance (XGBoost & Random Forest & Logistic Regression |coef|)
    feat_names = X_all.columns.tolist()
    lr_imp = np.abs(best_lr.named_steps["clf"].coef_[0])
    rf_imp = best_rf.feature_importances_
    xgb_imp = best_xgb.feature_importances_

    imp_df = pd.DataFrame({
        "Feature": feat_names,
        "LR_Abs_Coef": lr_imp,
        "RF_Importance": rf_imp,
        "XGB_Importance": xgb_imp,
    }).sort_values("XGB_Importance", ascending=False)
    imp_df.to_csv(os.path.join(RES_DIR, "feature_importance.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5))
    top_xgb = imp_df.sort_values("XGB_Importance", ascending=True).tail(12)
    axes[0].barh(top_xgb["Feature"], top_xgb["XGB_Importance"], color="#d62728")
    axes[0].set_title("XGBoost Feature Importance (Top 12)")

    top_rf = imp_df.sort_values("RF_Importance", ascending=True).tail(12)
    axes[1].barh(top_rf["Feature"], top_rf["RF_Importance"], color="#2ca02c")
    axes[1].set_title("Random Forest Importance (Top 12)")

    top_lr = imp_df.sort_values("LR_Abs_Coef", ascending=True).tail(12)
    axes[2].barh(top_lr["Feature"], top_lr["LR_Abs_Coef"], color="#1f77b4")
    axes[2].set_title("Logistic Regression |Std. Coef| (Top 12)")

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig13_feature_importance.png"))
    plt.close(fig)

    print("\nAll analyses, tables, figures, and models saved successfully!")


if __name__ == "__main__":
    main()
