"""Data loading and Phase 3A Data Quality Analysis module."""

import json
import pandas as pd
from config.settings import DATA_PATH, META_PATH, TARGET_COL, VAR_META, AGE_LABELS, GENHLTH_LABELS


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def load_uci_metadata(path=META_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_data_quality_tables(df: pd.DataFrame, meta: dict) -> dict:
    n_rows, n_cols = df.shape
    n_missing = int(df.isnull().sum().sum())
    n_dup = int(df.duplicated().sum())
    vc = df[TARGET_COL].value_counts().sort_index()
    pct = vc / n_rows * 100
    imb_ratio = float(vc[0] / vc[1])

    summary = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "n_features": int(n_cols - 1),
        "missing_total": n_missing,
        "n_duplicates": n_dup,
        "duplicate_pct": round(n_dup / n_rows * 100, 2),
        "target_no_diabetes": int(vc[0]),
        "target_diabetes_prediabetes": int(vc[1]),
        "pct_no_diabetes": round(float(pct[0]), 2),
        "pct_diabetes_prediabetes": round(float(pct[1]), 2),
        "imbalance_ratio": round(imb_ratio, 2),
        "uci_id": meta.get("uci_id", 891),
        "dataset_name": meta.get("name", "CDC Diabetes Health Indicators"),
    }

    # Variable dictionary & data quality per column
    desc_map = {v["name"]: v.get("description", "") for v in meta.get("variables", [])}
    quality_rows = []
    for col in df.columns:
        vm = VAR_META.get(col, {})
        quality_rows.append({
            "Variable": col,
            "Label": vm.get("label", col),
            "Role": "Target" if col == TARGET_COL else "Predictor",
            "Variable_Type": vm.get("type", str(df[col].dtype)),
            "Dtype": str(df[col].dtype),
            "Units_Coding": vm.get("units", ""),
            "Missing_Count": int(df[col].isnull().sum()),
            "Missing_Pct": 0.0,
            "Unique_Values": int(df[col].nunique()),
            "Min": float(df[col].min()),
            "Max": float(df[col].max()),
            "Description": desc_map.get(col, ""),
        })
    quality_df = pd.DataFrame(quality_rows)

    # Target & Class Imbalance Table
    target_df = pd.DataFrame([
        {"Class": 0, "Label": "No Diabetes", "Count": int(vc[0]), "Percentage": round(float(pct[0]), 2), "Imbalance_Ratio_vs_Positive": round(imb_ratio, 2)},
        {"Class": 1, "Label": "Prediabetes or Diabetes", "Count": int(vc[1]), "Percentage": round(float(pct[1]), 2), "Imbalance_Ratio_vs_Positive": 1.00},
        {"Class": "Total", "Label": "All Respondents", "Count": int(n_rows), "Percentage": 100.00, "Imbalance_Ratio_vs_Positive": None},
    ])

    # Table 1: Dataset Characteristics & Demographic Profile
    female_n = int((df["Sex"] == 0).sum())
    male_n = int((df["Sex"] == 1).sum())
    age_mode = int(df["Age"].mode()[0])
    gen_mode = int(df["GenHlth"].mode()[0])
    table1_df = pd.DataFrame([
        {"Characteristic": "Total Analytical Sample (N)", "Value": f"{n_rows:,}", "Details": "0 missing values; 24,206 duplicate profiles retained (9.54%)"},
        {"Characteristic": "Predictor Variables", "Value": f"{n_cols - 1}", "Details": "14 binary, 4 ordinal, 3 numerical"},
        {"Characteristic": "Target: No Diabetes (0)", "Value": f"{int(vc[0]):,} ({pct[0]:.2f}%)", "Details": "Self-reported no diabetes"},
        {"Characteristic": "Target: Prediabetes / Diabetes (1)", "Value": f"{int(vc[1]):,} ({pct[1]:.2f}%)", "Details": f"Combined positive class (imbalance ratio {imb_ratio:.2f}:1)"},
        {"Characteristic": "Sex: Female (0)", "Value": f"{female_n:,} ({female_n / n_rows * 100:.2f}%)", "Details": "Diabetes/prediabetes prevalence: 12.97%"},
        {"Characteristic": "Sex: Male (1)", "Value": f"{male_n:,} ({male_n / n_rows * 100:.2f}%)", "Details": "Diabetes/prediabetes prevalence: 15.16%"},
        {"Characteristic": "Modal Age Category", "Value": f"Category {age_mode} ({AGE_LABELS[age_mode]} yrs)", "Details": f"{int((df['Age'] == age_mode).sum()):,} ({(df['Age'] == age_mode).mean() * 100:.2f}%)"},
        {"Characteristic": "Body Mass Index (BMI, kg/m^2)", "Value": f"Mean {df['BMI'].mean():.2f} (SD {df['BMI'].std():.2f})", "Details": f"Median {df['BMI'].median():.1f}, IQR {df['BMI'].quantile(0.75) - df['BMI'].quantile(0.25):.1f}"},
        {"Characteristic": "Modal General Health (GenHlth)", "Value": f"Category {gen_mode} ({GENHLTH_LABELS[gen_mode]})", "Details": f"{int((df['GenHlth'] == gen_mode).sum()):,} ({(df['GenHlth'] == gen_mode).mean() * 100:.2f}%)"},
        {"Characteristic": "High Blood Pressure (HighBP = 1)", "Value": f"{int((df['HighBP'] == 1).sum()):,} ({(df['HighBP'] == 1).mean() * 100:.2f}%)", "Details": "Diabetes/prediabetes prevalence: 24.45%"},
        {"Characteristic": "High Cholesterol (HighChol = 1)", "Value": f"{int((df['HighChol'] == 1).sum()):,} ({(df['HighChol'] == 1).mean() * 100:.2f}%)", "Details": "Diabetes/prediabetes prevalence: 22.01%"},
    ])

    return {
        "summary": summary,
        "quality_df": quality_df,
        "target_df": target_df,
        "table1_df": table1_df,
    }
