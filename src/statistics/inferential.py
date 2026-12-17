"""Phase 3D: Inferential Statistical Analysis with Effect Sizes, CIs, and Benjamini-Hochberg FDR."""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from config.settings import CATEGORICAL_VARS, NUMERICAL_VARS, TARGET_COL, VAR_META, ALPHA


def _cramers_v_ci(v: float, n: int, min_dim: int, z: float = 1.96) -> tuple:
    """Approximate 95% CI for Cramer's V via Fisher z-like transformation on V."""
    # Bound v away from 1.0 for numerical stability
    v_clip = min(max(v, 1e-6), 0.9999)
    se = np.sqrt((1.0 - v_clip ** 2) ** 2 / max(n - 1, 1))
    low = max(0.0, v - z * se)
    high = min(1.0, v + z * se)
    return round(float(low), 4), round(float(high), 4)


def _interpret_cramers_v(v: float) -> str:
    if v >= 0.25:
        return "Strong association"
    if v >= 0.15:
        return "Moderate association"
    if v >= 0.08:
        return "Weak-to-moderate association"
    return "Negligible / very weak association"


def _interpret_cohens_d(d: float) -> str:
    ad = abs(d)
    if ad >= 0.80:
        return "Large practical difference"
    if ad >= 0.50:
        return "Medium practical difference"
    if ad >= 0.20:
        return "Small practical difference"
    return "Negligible practical difference"


def compute_inferential_tables(df: pd.DataFrame) -> dict:
    n_rows = len(df)

    # Table 5: Chi-square & Cramer's V
    chi_rows = []
    for col in CATEGORICAL_VARS:
        ct = pd.crosstab(df[col], df[TARGET_COL])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        min_dim = min(ct.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n_rows * min_dim)))
        ci_low, ci_high = _cramers_v_ci(cramers_v, n_rows, min_dim)
        chi_rows.append({
            "Variable": col,
            "Variable_Label": VAR_META.get(col, {}).get("label", col),
            "Test": "Pearson Chi-Square",
            "Chi2_Statistic": round(float(chi2), 2),
            "df": int(dof),
            "p_value": float(p_val),
            "Cramers_V": round(cramers_v, 4),
            "V_95CI_Lower": ci_low,
            "V_95CI_Upper": ci_high,
            "Interpretation": _interpret_cramers_v(cramers_v),
        })

    table5_df = pd.DataFrame(chi_rows).sort_values("Cramers_V", ascending=False).reset_index(drop=True)
    _, fdr_q, _, _ = multipletests(table5_df["p_value"].values, alpha=ALPHA, method="fdr_bh")
    table5_df["FDR_q_value"] = fdr_q
    table5_df["Significant_FDR_0_05"] = table5_df["FDR_q_value"] < ALPHA

    # Table 6: Numerical Group Comparisons (Welch t-test + Mann-Whitney U)
    num_rows = []
    for col in NUMERICAL_VARS:
        g0 = df.loc[df[TARGET_COL] == 0, col]
        g1 = df.loc[df[TARGET_COL] == 1, col]
        n0, n1 = len(g0), len(g1)

        t_stat, t_p = stats.ttest_ind(g1, g0, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(g1, g0, alternative="two-sided")

        mean_diff = float(g1.mean() - g0.mean())
        se_diff = float(np.sqrt(g1.var(ddof=1) / n1 + g0.var(ddof=1) / n0))
        ci_diff_low = mean_diff - 1.96 * se_diff
        ci_diff_high = mean_diff + 1.96 * se_diff

        s_pooled = np.sqrt(((n0 - 1) * g0.var(ddof=1) + (n1 - 1) * g1.var(ddof=1)) / (n0 + n1 - 2))
        cohens_d = float((g1.mean() - g0.mean()) / s_pooled)
        rank_biserial = float((2.0 * u_stat) / (n0 * n1) - 1.0)

        num_rows.append({
            "Variable": col,
            "Variable_Label": VAR_META.get(col, {}).get("label", col),
            "Mean_NoDiab": round(float(g0.mean()), 2),
            "Mean_Diab": round(float(g1.mean()), 2),
            "Mean_Diff": round(mean_diff, 2),
            "Diff_95CI_Lower": round(ci_diff_low, 2),
            "Diff_95CI_Upper": round(ci_diff_high, 2),
            "Welch_t": round(float(t_stat), 2),
            "t_p_value": float(t_p),
            "Cohens_d": round(cohens_d, 4),
            "Median_NoDiab": round(float(g0.median()), 2),
            "Median_Diab": round(float(g1.median()), 2),
            "MannWhitney_U": float(u_stat),
            "U_p_value": float(u_p),
            "Rank_Biserial_r": round(rank_biserial, 4),
            "Interpretation": _interpret_cohens_d(cohens_d),
        })

    table6_df = pd.DataFrame(num_rows)
    _, t_fdr, _, _ = multipletests(table6_df["t_p_value"].values, alpha=ALPHA, method="fdr_bh")
    _, u_fdr, _, _ = multipletests(table6_df["U_p_value"].values, alpha=ALPHA, method="fdr_bh")
    table6_df["t_FDR_q_value"] = t_fdr
    table6_df["U_FDR_q_value"] = u_fdr
    table6_df["Significant_FDR_0_05"] = (table6_df["t_FDR_q_value"] < ALPHA) & (table6_df["U_FDR_q_value"] < ALPHA)

    return {
        "table5_chi_square": table5_df,
        "table6_numerical_tests": table6_df,
    }
