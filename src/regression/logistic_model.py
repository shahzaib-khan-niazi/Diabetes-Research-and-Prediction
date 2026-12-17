"""Phase 3E: Multivariable Binary Logistic Regression, VIF, and Calibration Diagnostics."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from config.settings import ALL_FEATURES, TARGET_COL, VAR_META


def _hosmer_lemeshow_test(y_true: np.ndarray, y_prob: np.ndarray, g: int = 10) -> tuple:
    """Compute Hosmer-Lemeshow goodness-of-fit statistic across deciles of predicted risk."""
    data = pd.DataFrame({"y": y_true, "p": y_prob})
    data["decile"] = pd.qcut(data["p"], q=g, duplicates="drop")
    grouped = data.groupby("decile", observed=True)
    obs = grouped["y"].sum()
    exp = grouped["p"].sum()
    n_g = grouped["y"].count()
    # Avoid division by zero
    denom = exp * (1.0 - exp / n_g)
    valid = denom > 0
    hl_stat = float(((obs[valid] - exp[valid]) ** 2 / denom[valid]).sum())
    dof = max(int(valid.sum()) - 2, 1)
    p_val = float(1.0 - stats.chi2.cdf(hl_stat, dof))
    return round(hl_stat, 2), dof, p_val


def fit_logistic_regression(df: pd.DataFrame) -> dict:
    X = df[ALL_FEATURES]
    y = df[TARGET_COL]
    X_sm = sm.add_constant(X)

    model = sm.Logit(y, X_sm).fit(disp=False)
    conf = model.conf_int()

    vif_map = {
        X.columns[i]: round(float(variance_inflation_factor(X_sm.values, i + 1)), 3)
        for i in range(len(X.columns))
    }

    rows = []
    for feat in X_sm.columns:
        coef = float(model.params[feat])
        se = float(model.bse[feat])
        z_val = float(model.tvalues[feat])
        p_val = float(model.pvalues[feat])
        or_val = float(np.exp(coef))
        ci_low = float(np.exp(conf.loc[feat, 0]))
        ci_high = float(np.exp(conf.loc[feat, 1]))
        vm = VAR_META.get(feat, {})
        rows.append({
            "Variable": feat,
            "Variable_Label": "Intercept" if feat == "const" else vm.get("label", feat),
            "Reference_Unit": "Baseline" if feat == "const" else vm.get("ref", ""),
            "Coefficient": round(coef, 4),
            "Std_Error": round(se, 4),
            "Wald_z": round(z_val, 2),
            "p_value": p_val,
            "Odds_Ratio": round(or_val, 4),
            "OR_95CI_Lower": round(ci_low, 4),
            "OR_95CI_Upper": round(ci_high, 4),
            "VIF": vif_map.get(feat, None),
            "Significant_0_05": bool(p_val < 0.05),
        })

    table7_df = pd.DataFrame(rows)
    table8_df = table7_df[table7_df["Variable"] != "const"][
        ["Variable", "Variable_Label", "Reference_Unit", "Odds_Ratio", "OR_95CI_Lower", "OR_95CI_Upper", "p_value", "VIF", "Significant_0_05"]
    ].sort_values("Odds_Ratio", ascending=False).reset_index(drop=True)

    y_prob = model.predict(X_sm).values
    brier = float(brier_score_loss(y.values, y_prob))
    auc = float(roc_auc_score(y.values, y_prob))
    hl_stat, hl_df, hl_p = _hosmer_lemeshow_test(y.values, y_prob, g=10)

    # Nagelkerke Pseudo-R^2
    n = len(y)
    cox_snell = 1.0 - np.exp((2.0 / n) * (model.llnull - model.llf))
    max_r2 = 1.0 - np.exp((2.0 / n) * model.llnull)
    nagelkerke_r2 = float(cox_snell / max_r2)

    fit_stats = {
        "n_obs": int(model.nobs),
        "log_likelihood": round(float(model.llf), 2),
        "ll_null": round(float(model.llnull), 2),
        "llr_chi2": round(float(model.llr), 2),
        "llr_pvalue": float(model.llr_pvalue),
        "pseudo_r2_mcfadden": round(float(model.prsquared), 4),
        "pseudo_r2_nagelkerke": round(nagelkerke_r2, 4),
        "aic": round(float(model.aic), 2),
        "bic": round(float(model.bic), 2),
        "max_vif": max(vif_map.values()),
        "in_sample_roc_auc": round(auc, 4),
        "in_sample_brier_score": round(brier, 4),
        "hosmer_lemeshow_chi2": hl_stat,
        "hosmer_lemeshow_df": hl_df,
        "hosmer_lemeshow_p": hl_p,
    }

    return {
        "model": model,
        "table7_logit_results": table7_df,
        "table8_odds_ratios": table8_df,
        "fit_stats": fit_stats,
    }
