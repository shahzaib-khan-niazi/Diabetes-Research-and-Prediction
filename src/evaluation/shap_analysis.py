"""Phase 4 & 6: SHAP Explainability Analysis for XGBoost Classifier."""

import numpy as np
import pandas as pd
import shap
from config.settings import ALL_FEATURES, RANDOM_STATE


def compute_shap_analysis(xgb_model, X_test: pd.DataFrame, sample_size: int = 2000) -> dict:
    """Compute SHAP TreeExplainer values on a reproducible subsample of the untouched test set."""
    rng = np.random.RandomState(RANDOM_STATE)
    n_sub = min(sample_size, len(X_test))
    idx = rng.choice(len(X_test), size=n_sub, replace=False)
    X_sample = X_test.iloc[idx].copy()

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_sample)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_imp_df = pd.DataFrame({
        "Feature": ALL_FEATURES,
        "Mean_Abs_SHAP": np.round(mean_abs_shap, 4),
    }).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

    # Individual prediction example (highest-risk respondent in sample)
    probs = xgb_model.predict_proba(X_sample)[:, 1]
    high_idx = int(np.argmax(probs))
    indiv_df = pd.DataFrame({
        "Feature": ALL_FEATURES,
        "Feature_Value": X_sample.iloc[high_idx].values,
        "SHAP_Value": np.round(shap_values[high_idx], 4),
    }).sort_values("SHAP_Value", key=np.abs, ascending=False).reset_index(drop=True)

    return {
        "explainer": explainer,
        "X_sample": X_sample,
        "shap_values": shap_values,
        "shap_importance_df": shap_imp_df,
        "individual_high_risk_prob": round(float(probs[high_idx]), 4),
        "individual_explanation_df": indiv_df,
    }
