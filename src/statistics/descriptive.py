"""Phase 3B: Descriptive Statistics module (Tables 2, 3, and 4)."""

import numpy as np
import pandas as pd
from config.settings import (
    NUMERICAL_VARS, CATEGORICAL_VARS, TARGET_COL, VAR_META,
    AGE_LABELS, GENHLTH_LABELS, EDU_LABELS, INCOME_LABELS
)


def _format_cat_label(col: str, val: int) -> str:
    if col == "Age":
        return f"{val} ({AGE_LABELS.get(val, val)})"
    if col == "GenHlth":
        return f"{val} ({GENHLTH_LABELS.get(val, val)})"
    if col == "Education":
        return f"{val} ({EDU_LABELS.get(val, val)})"
    if col == "Income":
        return f"{val} ({INCOME_LABELS.get(val, val)})"
    if col == "Sex":
        return "0 (Female)" if val == 0 else "1 (Male)"
    if col == TARGET_COL:
        return "0 (No Diabetes)" if val == 0 else "1 (Prediabetes/Diabetes)"
    return "0 (No)" if val == 0 else "1 (Yes)"


def compute_descriptive_tables(df: pd.DataFrame) -> dict:
    n_total = len(df)
    g0_df = df[df[TARGET_COL] == 0]
    g1_df = df[df[TARGET_COL] == 1]

    # Table 2: Descriptive Statistics of Numerical Variables
    num_rows = []
    for col in NUMERICAL_VARS:
        vm = VAR_META.get(col, {})
        for grp_s, label in [(df[col], "Overall"), (g0_df[col], "No Diabetes (0)"), (g1_df[col], "Prediabetes/Diabetes (1)")]:
            q1 = grp_s.quantile(0.25)
            q3 = grp_s.quantile(0.75)
            num_rows.append({
                "Variable": col,
                "Variable_Label": vm.get("label", col),
                "Units": vm.get("units", ""),
                "Group": label,
                "N": int(len(grp_s)),
                "Mean": round(float(grp_s.mean()), 2),
                "SD": round(float(grp_s.std()), 2),
                "Median": round(float(grp_s.median()), 2),
                "Q1": round(float(q1), 2),
                "Q3": round(float(q3), 2),
                "IQR": round(float(q3 - q1), 2),
                "Min": round(float(grp_s.min()), 2),
                "Max": round(float(grp_s.max()), 2),
                "Skewness": round(float(grp_s.skew()), 2),
            })
    table2_df = pd.DataFrame(num_rows)

    # Table 3: Distribution of Categorical Variables
    cat_rows = []
    for col in [TARGET_COL] + CATEGORICAL_VARS:
        vm = VAR_META.get(col, {})
        vc = df[col].value_counts().sort_index()
        valid_n = int(df[col].notna().sum())
        for val, cnt in vc.items():
            diab_prev = df.loc[df[col] == val, TARGET_COL].mean() * 100 if col != TARGET_COL else np.nan
            cat_rows.append({
                "Variable": col,
                "Variable_Label": vm.get("label", col),
                "Category_Code": int(val),
                "Category_Label": _format_cat_label(col, int(val)),
                "Valid_Count": valid_n,
                "Frequency": int(cnt),
                "Percentage": round(float(cnt / n_total * 100), 2),
                "Diabetes_Prevalence_Pct": round(float(diab_prev), 2) if not np.isnan(diab_prev) else None,
            })
    table3_df = pd.DataFrame(cat_rows)

    # Table 4: Comparison of Characteristics by Diabetes Status (Consolidated Summary)
    comp_rows = []
    for col in NUMERICAL_VARS:
        vm = VAR_META.get(col, {})
        comp_rows.append({
            "Variable": col,
            "Label": vm.get("label", col),
            "Metric": "Mean (SD) / Median [IQR]",
            "Overall": f"{df[col].mean():.2f} ({df[col].std():.2f}) / {df[col].median():.1f} [{df[col].quantile(0.75)-df[col].quantile(0.25):.1f}]",
            "No_Diabetes_0": f"{g0_df[col].mean():.2f} ({g0_df[col].std():.2f}) / {g0_df[col].median():.1f} [{g0_df[col].quantile(0.75)-g0_df[col].quantile(0.25):.1f}]",
            "Prediabetes_Diabetes_1": f"{g1_df[col].mean():.2f} ({g1_df[col].std():.2f}) / {g1_df[col].median():.1f} [{g1_df[col].quantile(0.75)-g1_df[col].quantile(0.25):.1f}]",
        })
    for col in CATEGORICAL_VARS:
        vm = VAR_META.get(col, {})
        if df[col].nunique() == 2:
            c_all = int((df[col] == 1).sum())
            c_0 = int((g0_df[col] == 1).sum())
            c_1 = int((g1_df[col] == 1).sum())
            comp_rows.append({
                "Variable": col,
                "Label": f"{vm.get('label', col)} (=1)",
                "Metric": "n (%)",
                "Overall": f"{c_all:,} ({c_all / n_total * 100:.2f}%)",
                "No_Diabetes_0": f"{c_0:,} ({c_0 / len(g0_df) * 100:.2f}%)",
                "Prediabetes_Diabetes_1": f"{c_1:,} ({c_1 / len(g1_df) * 100:.2f}%)",
            })
        else:
            comp_rows.append({
                "Variable": col,
                "Label": vm.get("label", col),
                "Metric": "Mean (SD) / Median [IQR]",
                "Overall": f"{df[col].mean():.2f} ({df[col].std():.2f}) / {df[col].median():.1f} [{df[col].quantile(0.75)-df[col].quantile(0.25):.1f}]",
                "No_Diabetes_0": f"{g0_df[col].mean():.2f} ({g0_df[col].std():.2f}) / {g0_df[col].median():.1f} [{g0_df[col].quantile(0.75)-g0_df[col].quantile(0.25):.1f}]",
                "Prediabetes_Diabetes_1": f"{g1_df[col].mean():.2f} ({g1_df[col].std():.2f}) / {g1_df[col].median():.1f} [{g1_df[col].quantile(0.75)-g1_df[col].quantile(0.25):.1f}]",
            })
    table4_df = pd.DataFrame(comp_rows)

    return {
        "table2_numerical": table2_df,
        "table3_categorical": table3_df,
        "table4_stratified": table4_df,
    }
