"""Per-patient SHAP explanation helper for all 4 trained classifiers."""

import numpy as np
import pandas as pd
import shap
from config.settings import ALL_FEATURES


def compute_patient_shap(model_name: str, model, X_in: pd.DataFrame, X_bg: pd.DataFrame | None = None) -> dict:
    """
    Compute exact per-patient SHAP values for the selected model and input row.
    Returns a dict with keys: explainer_name, scale_label, contributions_df.
    Raises ValueError or RuntimeError on unsupported model or SHAP failure.
    """
    if model_name == "Logistic Regression":
        if not hasattr(model, "named_steps") or "scaler" not in model.named_steps or "clf" not in model.named_steps:
            raise ValueError("Logistic Regression pipeline must contain 'scaler' and 'clf' steps.")
        if X_bg is None or len(X_bg) == 0:
            raise ValueError("Background dataset is required for LinearExplainer.")
        scaler = model.named_steps["scaler"]
        clf = model.named_steps["clf"]
        X_bg_scaled = scaler.transform(X_bg[ALL_FEATURES])
        X_in_scaled = scaler.transform(X_in[ALL_FEATURES])
        explainer = shap.LinearExplainer(clf, X_bg_scaled)
        raw_sv = explainer.shap_values(X_in_scaled)
        explainer_name = "LinearExplainer"
        scale_label = "Log-Odds"
    elif model_name in ("XGBoost", "Random Forest", "Decision Tree"):
        explainer = shap.TreeExplainer(model)
        raw_sv = explainer.shap_values(X_in[ALL_FEATURES])
        explainer_name = "TreeExplainer"
        scale_label = "Log-Odds" if model_name == "XGBoost" else "Probability (Class 1)"
    else:
        raise ValueError(f"Unsupported model type for SHAP explanation: {model_name}")

    # Normalize SHAP output across binary classifier conventions
    if isinstance(raw_sv, list):
        arr = np.asarray(raw_sv[1] if len(raw_sv) > 1 else raw_sv[0])
        sv = arr[0] if arr.ndim == 2 else arr
    else:
        arr = np.asarray(raw_sv)
        if arr.ndim == 3:
            sv = arr[0, :, 1]
        elif arr.ndim == 2:
            sv = arr[0]
        else:
            sv = arr

    if len(sv) != len(ALL_FEATURES):
        raise RuntimeError(f"Unexpected SHAP vector length {len(sv)} (expected {len(ALL_FEATURES)}).")

    vals = X_in[ALL_FEATURES].iloc[0].values
    df_contrib = pd.DataFrame({
        "Feature": ALL_FEATURES,
        "Input_Value": vals,
        "SHAP_Value": np.round(sv.astype(float), 5),
    })
    df_contrib["Direction"] = np.where(
        df_contrib["SHAP_Value"] > 0,
        "Positive (+ Risk)",
        np.where(df_contrib["SHAP_Value"] < 0, "Negative (- Risk)", "Neutral (0)"),
    )
    df_contrib = df_contrib.sort_values("SHAP_Value", key=np.abs, ascending=False).reset_index(drop=True)

    return {
        "explainer_name": explainer_name,
        "scale_label": scale_label,
        "contributions_df": df_contrib,
    }
