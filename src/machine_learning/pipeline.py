"""Phase 4: Leakage-Free Nested 5x5 Stratified Cross-Validation & Independent Test-Set Pipeline."""

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config.settings import ALL_FEATURES, MODELS_DIR, RANDOM_STATE, TARGET_COL, TEST_SIZE


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1]) if i < n_bins - 1 else (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if mask.sum() > 0:
            acc_bin = y_true[mask].mean()
            conf_bin = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc_bin - conf_bin)
    return round(float(ece), 4)


def _build_search_estimator(model_name: str, scale_pos_wt: float, inner_cv: StratifiedKFold):
    """Build leakage-free Pipeline + ColumnTransformer + inner CV hyperparameter search."""
    if model_name == "Logistic Regression":
        preproc = ColumnTransformer(
            [("scaler", StandardScaler(), ALL_FEATURES)],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        pipe = Pipeline([
            ("scaler", preproc),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ])
        search = GridSearchCV(
            pipe,
            param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1,
        )
        space_desc = "GridSearchCV: clf__C in [0.01, 0.1, 1.0, 10.0]"
    elif model_name == "Decision Tree":
        preproc = ColumnTransformer(
            [("pass", "passthrough", ALL_FEATURES)],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        pipe = Pipeline([
            ("preproc", preproc),
            ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        search = RandomizedSearchCV(
            pipe,
            param_distributions={
                "clf__max_depth": [5, 7, 10, 12],
                "clf__min_samples_leaf": [20, 50, 100],
                "clf__min_samples_split": [50, 100, 200],
            },
            n_iter=6,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        space_desc = "RandomizedSearchCV (6 iter): max_depth [5,7,10,12], min_samples_leaf [20,50,100], min_samples_split [50,100,200]"
    elif model_name == "Random Forest":
        preproc = ColumnTransformer(
            [("pass", "passthrough", ALL_FEATURES)],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        pipe = Pipeline([
            ("preproc", preproc),
            ("clf", RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=RANDOM_STATE)),
        ])
        search = RandomizedSearchCV(
            pipe,
            param_distributions={
                "clf__n_estimators": [100, 150],
                "clf__max_depth": [10, 14, 18],
                "clf__min_samples_leaf": [20, 50],
            },
            n_iter=4,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        space_desc = "RandomizedSearchCV (4 iter): n_estimators [100,150], max_depth [10,14,18], min_samples_leaf [20,50]"
    elif model_name == "XGBoost":
        preproc = ColumnTransformer(
            [("pass", "passthrough", ALL_FEATURES)],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        pipe = Pipeline([
            ("preproc", preproc),
            ("clf", XGBClassifier(
                scale_pos_weight=scale_pos_wt,
                eval_metric="logloss",
                n_jobs=1,
                random_state=RANDOM_STATE,
            )),
        ])
        search = RandomizedSearchCV(
            pipe,
            param_distributions={
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 5, 7],
                "clf__learning_rate": [0.05, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
            n_iter=6,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        space_desc = "RandomizedSearchCV (6 iter): n_estimators [100,200], max_depth [3,5,7], learning_rate [0.05,0.1], subsample [0.8,1.0]"
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return search, space_desc


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "Specificity": round(float(spec), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def run_ml_pipeline(df: pd.DataFrame, retrain: bool = False, run_nested_cv: bool = True) -> dict:
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].copy()

    # Independent 80:20 stratified train/test split (test set never touched during CV/tuning)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    model_names = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
    model_files = {
        "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
        "Decision Tree": MODELS_DIR / "decision_tree.joblib",
        "Random Forest": MODELS_DIR / "random_forest.joblib",
        "XGBoost": MODELS_DIR / "xgboost.joblib",
    }

    fold_rows = []
    param_rows = []
    search_spaces = {}

    if run_nested_cv:
        for fold_idx, (tr_idx, val_idx) in enumerate(outer_cv.split(X_train, y_train), start=1):
            print(f"[Nested CV] Starting Outer Fold {fold_idx}/5...", flush=True)
            X_tr_f, y_tr_f = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
            X_val_f, y_val_f = X_train.iloc[val_idx], y_train.iloc[val_idx]

            neg_f = int((y_tr_f == 0).sum())
            pos_f = int((y_tr_f == 1).sum())
            spw_f = neg_f / pos_f

            for mname in model_names:
                search, space_desc = _build_search_estimator(mname, spw_f, inner_cv)
                search_spaces[mname] = space_desc
                search.fit(X_tr_f, y_tr_f)

                best_pipe = search.best_estimator_
                y_val_prob = best_pipe.predict_proba(X_val_f)[:, 1]
                m_dict = _compute_metrics(y_val_f.values, y_val_prob, threshold=0.50)
                print(f"  Fold {fold_idx} | {mname}: ROC-AUC={m_dict['ROC_AUC']:.4f}, PR-AUC={m_dict['PR_AUC']:.4f}", flush=True)

                fold_rows.append({
                    "Model": mname,
                    "Outer_Fold": fold_idx,
                    "Outer_Train_N": len(y_tr_f),
                    "Outer_Val_N": len(y_val_f),
                    "Outer_Train_Pos_Pct": round(float(y_tr_f.mean() * 100), 2),
                    "Outer_Val_Pos_Pct": round(float(y_val_f.mean() * 100), 2),
                    "Inner_Best_ROC_AUC": round(float(search.best_score_), 4),
                    **m_dict,
                })
                param_rows.append({
                    "Model": mname,
                    "Outer_Fold": fold_idx,
                    "Inner_CV_ROC_AUC": round(float(search.best_score_), 4),
                    "Best_Parameters": str(search.best_params_),
                    "Scale_Pos_Weight_Fold": round(spw_f, 4) if mname == "XGBoost" else None,
                })

    nested_fold_df = pd.DataFrame(fold_rows)
    nested_params_df = pd.DataFrame(param_rows)

    # Summarize Nested CV across outer folds (Mean & SD)
    summary_rows = []
    if not nested_fold_df.empty:
        metrics_cols = ["ROC_AUC", "PR_AUC", "Recall", "Specificity", "Precision", "F1_Score", "Accuracy"]
        for mname in model_names:
            sub = nested_fold_df[nested_fold_df["Model"] == mname]
            row = {"Model": mname, "Outer_Folds": 5, "Inner_Folds": 5}
            for col in metrics_cols:
                row[f"{col}_Mean"] = round(float(sub[col].mean()), 4)
                row[f"{col}_SD"] = round(float(sub[col].std(ddof=1)), 4)
            summary_rows.append(row)
    nested_summary_df = pd.DataFrame(summary_rows)

    # Final model tuning on complete X_train using 5-fold inner CV, then single evaluation on untouched X_test
    neg_train = int((y_train == 0).sum())
    pos_train = int((y_train == 1).sum())
    scale_pos_wt_full = neg_train / pos_train

    final_models = {}
    config_rows = []

    for mname in model_names:
        search, space_desc = _build_search_estimator(mname, scale_pos_wt_full, inner_cv)
        search_spaces[mname] = space_desc
        if retrain or not model_files[mname].exists():
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            # Save LR as Pipeline (scaler + clf), tree models as fitted clf for SHAP TreeExplainer compatibility
            if mname == "Logistic Regression":
                joblib.dump(best_pipe, model_files[mname])
                final_models[mname] = best_pipe
            else:
                clf_fitted = best_pipe.named_steps["clf"]
                joblib.dump(clf_fitted, model_files[mname])
                final_models[mname] = clf_fitted
            best_p_str = str(search.best_params_)
        else:
            final_models[mname] = joblib.load(model_files[mname])
            if mname == "Logistic Regression":
                p = final_models[mname].named_steps["clf"].get_params()
                best_p_str = f"C={p['C']}, solver={p['solver']}, class_weight=balanced"
            else:
                p = final_models[mname].get_params()
                best_p_str = str({k: p[k] for k in p if k in ("n_estimators", "max_depth", "min_samples_leaf", "min_samples_split", "learning_rate", "subsample", "scale_pos_weight") and p[k] is not None})

        config_rows.append({
            "Model": mname,
            "Preprocessing": "ColumnTransformer(StandardScaler) inside Pipeline" if mname == "Logistic Regression" else "ColumnTransformer(passthrough) inside Pipeline",
            "Imbalance_Strategy": f"scale_pos_weight={scale_pos_wt_full:.3f} (fit per outer fold)" if mname == "XGBoost" else "class_weight='balanced'",
            "Nested_CV_Design": "5-Fold Outer Stratified CV x 5-Fold Inner Stratified CV",
            "Search_Space": space_desc,
            "Final_Train_Selected_Hyperparameters": best_p_str,
        })

    table9_df = pd.DataFrame(config_rows)

    # Independent Test-Set Evaluation (n = 50,736; evaluated once)
    test_rows = []
    cm_rows = []
    calib_rows = []
    roc_data = {}
    pr_data = {}
    cm_data = {}
    calib_curves = {}
    reports_txt = []

    y_test_np = y_test.values
    for mname in model_names:
        mdl = final_models[mname]
        y_prob = mdl.predict_proba(X_test)[:, 1]
        m_dict = _compute_metrics(y_test_np, y_prob, threshold=0.50)

        brier = brier_score_loss(y_test_np, y_prob)
        ece = _expected_calibration_error(y_test_np, y_prob, n_bins=10)
        fpr, tpr, _ = roc_curve(y_test_np, y_prob)
        p_curve, r_curve, _ = precision_recall_curve(y_test_np, y_prob)
        prob_true, prob_pred = calibration_curve(y_test_np, y_prob, n_bins=10, strategy="uniform")

        nested_auc_mean = float(nested_summary_df.loc[nested_summary_df["Model"] == mname, "ROC_AUC_Mean"].values[0]) if not nested_summary_df.empty else np.nan
        nested_auc_sd = float(nested_summary_df.loc[nested_summary_df["Model"] == mname, "ROC_AUC_SD"].values[0]) if not nested_summary_df.empty else np.nan

        test_rows.append({
            "Model": mname,
            "Nested_CV_ROC_AUC_Mean": nested_auc_mean,
            "Nested_CV_ROC_AUC_SD": nested_auc_sd,
            "Test_Accuracy": m_dict["Accuracy"],
            "Test_Precision": m_dict["Precision"],
            "Test_Recall": m_dict["Recall"],
            "Test_Specificity": m_dict["Specificity"],
            "Test_F1": m_dict["F1_Score"],
            "Test_ROC_AUC": m_dict["ROC_AUC"],
            "Test_PR_AUC": m_dict["PR_AUC"],
            "TN": m_dict["TN"], "FP": m_dict["FP"], "FN": m_dict["FN"], "TP": m_dict["TP"],
        })
        cm_rows.append({
            "Model": mname,
            "Test_N": len(y_test_np),
            "TN": m_dict["TN"], "FP": m_dict["FP"], "FN": m_dict["FN"], "TP": m_dict["TP"],
            "Sensitivity_Recall": m_dict["Recall"],
            "Specificity": m_dict["Specificity"],
        })
        calib_rows.append({
            "Model": mname,
            "Test_ROC_AUC": m_dict["ROC_AUC"],
            "Test_PR_AUC": m_dict["PR_AUC"],
            "Brier_Score": round(float(brier), 4),
            "ECE_10_Bins": ece,
            "Mean_Pred_Prob": round(float(y_prob.mean()), 4),
            "Observed_Positive_Rate": round(float(y_test_np.mean()), 4),
        })

        roc_data[mname] = (fpr, tpr, m_dict["ROC_AUC"])
        pr_data[mname] = (r_curve, p_curve, m_dict["PR_AUC"])
        cm_data[mname] = np.array([[m_dict["TN"], m_dict["FP"]], [m_dict["FN"], m_dict["TP"]]])
        calib_curves[mname] = (prob_pred, prob_true, brier)
        y_pred = (y_prob >= 0.50).astype(int)
        reports_txt.append(f"=== {mname} ===\n{classification_report(y_test_np, y_pred, target_names=['No Diabetes (0)', 'Prediabetes/Diabetes (1)'])}")

    final_test_df = pd.DataFrame(test_rows)
    final_cm_df = pd.DataFrame(cm_rows)
    table13_df = pd.DataFrame(calib_rows)

    lr_imp = np.abs(final_models["Logistic Regression"].named_steps["clf"].coef_[0])
    dt_imp = final_models["Decision Tree"].feature_importances_
    rf_imp = final_models["Random Forest"].feature_importances_
    xgb_imp = final_models["XGBoost"].feature_importances_

    feat_imp_df = pd.DataFrame({
        "Feature": ALL_FEATURES,
        "XGB_Importance": np.round(xgb_imp, 4),
        "RF_Importance": np.round(rf_imp, 4),
        "DT_Importance": np.round(dt_imp, 4),
        "LR_Abs_Std_Coef": np.round(lr_imp, 4),
    }).sort_values("XGB_Importance", ascending=False).reset_index(drop=True)

    return {
        "models": final_models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "nested_cv_fold_results": nested_fold_df,
        "nested_cv_summary": nested_summary_df,
        "nested_cv_best_parameters": nested_params_df,
        "final_test_set_results": final_test_df,
        "final_confusion_matrices": final_cm_df,
        "table9_config": table9_df,
        "table10_performance": final_test_df,
        "table11_cv": nested_summary_df,
        "table12_feat_imp": feat_imp_df,
        "table13_calibration": table13_df,
        "roc_data": roc_data,
        "pr_data": pr_data,
        "cm_data": cm_data,
        "calib_curves": calib_curves,
        "classification_reports": "\n".join(reports_txt),
    }
