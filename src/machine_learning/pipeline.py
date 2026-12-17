"""Phase 4: Reproducible Machine Learning Pipeline, CV, Tuning, Evaluation, and Calibration."""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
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
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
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


def run_ml_pipeline(df: pd.DataFrame, retrain: bool = False) -> dict:
    X = df[ALL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    neg_train = int((y_train == 0).sum())
    pos_train = int((y_train == 1).sum())
    scale_pos_wt = neg_train / pos_train

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    model_files = {
        "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
        "Decision Tree": MODELS_DIR / "decision_tree.joblib",
        "Random Forest": MODELS_DIR / "random_forest.joblib",
        "XGBoost": MODELS_DIR / "xgboost.joblib",
    }

    search_spaces = {
        "Logistic Regression": ("RandomizedSearchCV (4 iter, 5-fold)", "clf__C in [0.01, 0.1, 1.0, 10.0]; class_weight='balanced'"),
        "Decision Tree": ("RandomizedSearchCV (8 iter, 5-fold)", "max_depth in [5,7,10,12]; min_samples_leaf in [20,50,100]; min_samples_split in [50,100,200]; class_weight='balanced'"),
        "Random Forest": ("RandomizedSearchCV (6 iter, 3-fold)", "n_estimators in [100,150]; max_depth in [10,14,18]; min_samples_leaf in [20,50]; class_weight='balanced'"),
        "XGBoost": ("RandomizedSearchCV (8 iter, 5-fold)", f"n_estimators in [100,200]; max_depth in [3,5,7]; lr in [0.05,0.1]; subsample in [0.8,1.0]; scale_pos_weight={scale_pos_wt:.3f}"),
    }

    if not retrain and all(p.exists() for p in model_files.values()):
        models = {name: joblib.load(p) for name, p in model_files.items()}
    else:
        lr_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE))
        ])
        lr_search = RandomizedSearchCV(
            lr_pipe, {"clf__C": [0.01, 0.1, 1.0, 10.0]},
            n_iter=4, scoring="roc_auc", cv=cv5, n_jobs=-1, random_state=RANDOM_STATE
        ).fit(X_train, y_train)

        dt_search = RandomizedSearchCV(
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"max_depth": [5, 7, 10, 12], "min_samples_leaf": [20, 50, 100], "min_samples_split": [50, 100, 200]},
            n_iter=8, scoring="roc_auc", cv=cv5, n_jobs=-1, random_state=RANDOM_STATE
        ).fit(X_train, y_train)

        cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        rf_search = RandomizedSearchCV(
            RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
            {"n_estimators": [100, 150], "max_depth": [10, 14, 18], "min_samples_leaf": [20, 50]},
            n_iter=6, scoring="roc_auc", cv=cv3, n_jobs=-1, random_state=RANDOM_STATE
        ).fit(X_train, y_train)

        xgb_search = RandomizedSearchCV(
            XGBClassifier(scale_pos_weight=scale_pos_wt, eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE),
            {"n_estimators": [100, 200], "max_depth": [3, 5, 7], "learning_rate": [0.05, 0.1], "subsample": [0.8, 1.0]},
            n_iter=8, scoring="roc_auc", cv=cv5, n_jobs=-1, random_state=RANDOM_STATE
        ).fit(X_train, y_train)

        models = {
            "Logistic Regression": lr_search.best_estimator_,
            "Decision Tree": dt_search.best_estimator_,
            "Random Forest": rf_search.best_estimator_,
            "XGBoost": xgb_search.best_estimator_,
        }
        for name, mdl in models.items():
            joblib.dump(mdl, model_files[name])

    # Table 9: Model Configuration & Hyperparameters
    config_rows = []
    for name, mdl in models.items():
        if name == "Logistic Regression":
            p = mdl.named_steps["clf"].get_params()
            best_str = f"C={p['C']}, solver={p['solver']}, max_iter={p['max_iter']}, class_weight=balanced"
            preproc = "StandardScaler (fit on train folds)"
        elif name == "Decision Tree":
            p = mdl.get_params()
            best_str = f"max_depth={p['max_depth']}, min_samples_leaf={p['min_samples_leaf']}, min_samples_split={p['min_samples_split']}, class_weight=balanced"
            preproc = "None (tree-based)"
        elif name == "Random Forest":
            p = mdl.get_params()
            best_str = f"n_estimators={p['n_estimators']}, max_depth={p['max_depth']}, min_samples_leaf={p['min_samples_leaf']}, class_weight=balanced"
            preproc = "None (tree-based)"
        else:
            p = mdl.get_params()
            best_str = f"n_estimators={p['n_estimators']}, max_depth={p['max_depth']}, learning_rate={p['learning_rate']}, subsample={p['subsample']}, scale_pos_weight={p['scale_pos_weight']:.3f}"
            preproc = "None (gradient-boosted trees)"

        method, space = search_spaces[name]
        config_rows.append({
            "Model": name,
            "Preprocessing": preproc,
            "Imbalance_Strategy": f"scale_pos_weight={scale_pos_wt:.3f}" if name == "XGBoost" else "class_weight='balanced'",
            "Tuning_Method": method,
            "Search_Space": space,
            "Selected_Hyperparameters": best_str,
        })
    table9_df = pd.DataFrame(config_rows)

    # Table 11: Uniform 5-Fold Stratified Cross-Validation Results on Training Set
    cv_rows = []
    for name, mdl in models.items():
        cv_res = cross_validate(
            mdl, X_train, y_train, cv=cv5,
            scoring=["roc_auc", "average_precision", "recall", "precision", "f1", "accuracy"],
            n_jobs=-1
        )
        cv_rows.append({
            "Model": name,
            "CV_Folds": 5,
            "CV_ROC_AUC_Mean": round(float(cv_res["test_roc_auc"].mean()), 4),
            "CV_ROC_AUC_SD": round(float(cv_res["test_roc_auc"].std()), 4),
            "CV_PR_AUC_Mean": round(float(cv_res["test_average_precision"].mean()), 4),
            "CV_Recall_Mean": round(float(cv_res["test_recall"].mean()), 4),
            "CV_Precision_Mean": round(float(cv_res["test_precision"].mean()), 4),
            "CV_F1_Mean": round(float(cv_res["test_f1"].mean()), 4),
            "CV_Accuracy_Mean": round(float(cv_res["test_accuracy"].mean()), 4),
        })
    table11_df = pd.DataFrame(cv_rows)

    # Table 10 & Table 13: Test Set Evaluation + Calibration
    perf_rows = []
    calib_rows = []
    roc_data = {}
    pr_data = {}
    cm_data = {}
    calib_curves = {}
    reports_txt = []

    y_test_np = y_test.values
    for name, mdl in models.items():
        y_prob = mdl.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        acc = accuracy_score(y_test_np, y_pred)
        prec = precision_score(y_test_np, y_pred)
        rec = recall_score(y_test_np, y_pred)
        f1 = f1_score(y_test_np, y_pred)
        auc = roc_auc_score(y_test_np, y_prob)
        pr_auc = average_precision_score(y_test_np, y_prob)
        cm = confusion_matrix(y_test_np, y_pred)
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        spec = tn / (tn + fp)
        brier = brier_score_loss(y_test_np, y_prob)
        ece = _expected_calibration_error(y_test_np, y_prob, n_bins=10)

        fpr, tpr, _ = roc_curve(y_test_np, y_prob)
        p_curve, r_curve, _ = precision_recall_curve(y_test_np, y_prob)
        prob_true, prob_pred = calibration_curve(y_test_np, y_prob, n_bins=10, strategy="uniform")

        cv_auc_val = float(table11_df.loc[table11_df["Model"] == name, "CV_ROC_AUC_Mean"].values[0])
        perf_rows.append({
            "Model": name,
            "CV_ROC_AUC": cv_auc_val,
            "Test_Accuracy": round(float(acc), 4),
            "Test_Precision": round(float(prec), 4),
            "Test_Recall": round(float(rec), 4),
            "Test_Specificity": round(float(spec), 4),
            "Test_F1": round(float(f1), 4),
            "Test_ROC_AUC": round(float(auc), 4),
            "Test_PR_AUC": round(float(pr_auc), 4),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
        calib_rows.append({
            "Model": name,
            "Test_ROC_AUC": round(float(auc), 4),
            "Test_PR_AUC": round(float(pr_auc), 4),
            "Brier_Score": round(float(brier), 4),
            "ECE_10_Bins": ece,
            "Mean_Pred_Prob": round(float(y_prob.mean()), 4),
            "Observed_Positive_Rate": round(float(y_test_np.mean()), 4),
        })

        roc_data[name] = (fpr, tpr, auc)
        pr_data[name] = (r_curve, p_curve, pr_auc)
        cm_data[name] = cm
        calib_curves[name] = (prob_pred, prob_true, brier)
        reports_txt.append(f"=== {name} ===\n{classification_report(y_test_np, y_pred, target_names=['No Diabetes (0)', 'Prediabetes/Diabetes (1)'])}")

    table10_df = pd.DataFrame(perf_rows)
    table13_df = pd.DataFrame(calib_rows)

    # Feature Importance (Table 12 base)
    lr_imp = np.abs(models["Logistic Regression"].named_steps["clf"].coef_[0])
    dt_imp = models["Decision Tree"].feature_importances_
    rf_imp = models["Random Forest"].feature_importances_
    xgb_imp = models["XGBoost"].feature_importances_

    feat_imp_df = pd.DataFrame({
        "Feature": ALL_FEATURES,
        "XGB_Importance": np.round(xgb_imp, 4),
        "RF_Importance": np.round(rf_imp, 4),
        "DT_Importance": np.round(dt_imp, 4),
        "LR_Abs_Std_Coef": np.round(lr_imp, 4),
    }).sort_values("XGB_Importance", ascending=False).reset_index(drop=True)

    return {
        "models": models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "table9_config": table9_df,
        "table10_performance": table10_df,
        "table11_cv": table11_df,
        "table12_feat_imp": feat_imp_df,
        "table13_calibration": table13_df,
        "roc_data": roc_data,
        "pr_data": pr_data,
        "cm_data": cm_data,
        "calib_curves": calib_curves,
        "classification_reports": "\n".join(reports_txt),
    }
