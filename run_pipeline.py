"""Master reproducible pipeline orchestrator for the Diabetes Research Platform."""

import json
import logging
from datetime import datetime

from config.settings import LOG_DIR, MODEL_RESULTS_DIR, ensure_directories
from src.data.loader import compute_data_quality_tables, load_dataset, load_uci_metadata
from src.evaluation.shap_analysis import compute_shap_analysis
from src.machine_learning.pipeline import run_ml_pipeline
from src.regression.logistic_model import fit_logistic_regression
from src.statistics.descriptive import compute_descriptive_tables
from src.statistics.inferential import compute_inferential_tables
from src.utils.exporters import export_all_tables
from src.visualization.plots import generate_all_figures, generate_nested_cv_figures


def main(retrain_ml: bool = True, run_nested_cv: bool = True):
    ensure_directories()
    log_path = LOG_DIR / "pipeline_execution.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger("DiabetesPipeline")
    log.info("Starting reproducible Diabetes Research Pipeline...")

    # Phase 2 & 3A: Data Loading & Quality
    df = load_dataset()
    meta = load_uci_metadata()
    dq = compute_data_quality_tables(df, meta)
    with open(MODEL_RESULTS_DIR / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump(dq["summary"], f, indent=2)
    log.info("Loaded dataset: %d rows x %d cols (0 missing).", dq["summary"]["n_rows"], dq["summary"]["n_cols"])

    # Phase 3B: Descriptive Statistics
    desc = compute_descriptive_tables(df)
    log.info("Computed descriptive tables (Tables 2, 3, 4).")

    # Phase 3D: Inferential Statistics
    inf = compute_inferential_tables(df)
    log.info("Computed inferential tests with BH FDR correction (Tables 5, 6).")

    # Phase 3E: Multivariable Logistic Regression
    logit_res = fit_logistic_regression(df)
    with open(MODEL_RESULTS_DIR / "logistic_regression_fit.json", "w", encoding="utf-8") as f:
        json.dump(logit_res["fit_stats"], f, indent=2)
    log.info("Fitted multivariable Logit: Pseudo-R2=%.4f, max VIF=%.3f",
             logit_res["fit_stats"]["pseudo_r2_mcfadden"], logit_res["fit_stats"]["max_vif"])

    # Phase 4: Nested 5x5 Stratified Cross-Validation & Independent Test-Set Evaluation
    ml_res = run_ml_pipeline(df, retrain=retrain_ml, run_nested_cv=run_nested_cv)
    with open(MODEL_RESULTS_DIR / "classification_reports.txt", "w", encoding="utf-8") as f:
        f.write(ml_res["classification_reports"])
    ml_res["nested_cv_fold_results"].to_csv(MODEL_RESULTS_DIR / "nested_cv_fold_results.csv", index=False)
    ml_res["nested_cv_summary"].to_csv(MODEL_RESULTS_DIR / "nested_cv_summary.csv", index=False)
    ml_res["nested_cv_best_parameters"].to_csv(MODEL_RESULTS_DIR / "nested_cv_best_parameters.csv", index=False)
    ml_res["final_test_set_results"].to_csv(MODEL_RESULTS_DIR / "final_test_set_results.csv", index=False)
    ml_res["final_confusion_matrices"].to_csv(MODEL_RESULTS_DIR / "final_confusion_matrices.csv", index=False)
    ml_res["table10_performance"].to_csv(MODEL_RESULTS_DIR / "model_comparison.csv", index=False)
    log.info("Completed Nested 5x5 CV and untouched test-set evaluation (n=%d).", len(ml_res["y_test"]))

    # Phase 4/6: SHAP Explainability
    shap_res = compute_shap_analysis(ml_res["models"]["XGBoost"], ml_res["X_test"], sample_size=2000)
    shap_res["shap_importance_df"].to_csv(MODEL_RESULTS_DIR / "shap_importance.csv", index=False)
    shap_res["individual_explanation_df"].to_csv(MODEL_RESULTS_DIR / "shap_individual_example.csv", index=False)
    table12_merged = ml_res["table12_feat_imp"].merge(shap_res["shap_importance_df"], on="Feature", how="left")
    table12_merged.to_csv(MODEL_RESULTS_DIR / "feature_importance.csv", index=False)
    log.info("Completed SHAP TreeExplainer analysis (n=2,000 test subsample).")

    # Phase 5: Export Publication Tables 1-13 + Quality Dictionary
    tables_to_export = {
        "table01_dataset_profile": dq["table1_df"],
        "table02_numerical_descriptive": desc["table2_numerical"],
        "table03_categorical_distribution": desc["table3_categorical"],
        "table04_stratified_comparison": desc["table4_stratified"],
        "table05_chi_square_cramers_v": inf["table5_chi_square"],
        "table06_numerical_group_tests": inf["table6_numerical_tests"],
        "table07_logistic_regression": logit_res["table7_logit_results"],
        "table08_adjusted_odds_ratios": logit_res["table8_odds_ratios"],
        "table09_ml_configuration": ml_res["table9_config"],
        "table10_ml_performance": ml_res["table10_performance"],
        "table11_cross_validation": ml_res["table11_cv"],
        "table12_feature_importance": table12_merged,
        "table13_model_calibration": ml_res["table13_calibration"],
        "nested_cv_fold_results": ml_res["nested_cv_fold_results"],
        "nested_cv_summary": ml_res["nested_cv_summary"],
        "nested_cv_best_parameters": ml_res["nested_cv_best_parameters"],
        "final_test_set_results": ml_res["final_test_set_results"],
        "final_confusion_matrices": ml_res["final_confusion_matrices"],
        "data_quality_dictionary": dq["quality_df"],
        "target_imbalance_summary": dq["target_df"],
    }
    exported = export_all_tables(tables_to_export)
    log.info("Exported %d tables to CSV, LaTeX, and %s.", len(tables_to_export), exported["excel"])

    # Phase 6: Generate 19 Publication Figures (PNG + PDF + SVG)
    generate_all_figures(df, inf["table5_chi_square"], logit_res["table7_logit_results"], ml_res, shap_res)
    generate_nested_cv_figures(ml_res["nested_cv_fold_results"], ml_res["nested_cv_summary"])
    log.info("Generated 19 publication-quality figures in PNG (300 DPI), PDF, and SVG formats.")

    log.info("Pipeline completed successfully at %s.", datetime.now().isoformat())


if __name__ == "__main__":
    main(retrain_ml=True, run_nested_cv=True)
