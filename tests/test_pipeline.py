"""Automated QA test suite for Diabetes Risk Prediction Research Platform."""

import json
import joblib
import pandas as pd
from config.settings import (
    ALL_FEATURES, BASE_DIR, DATA_PATH, FIG_PDF_DIR, FIG_PNG_DIR, FIG_SVG_DIR,
    LATEX_DIR, META_PATH, MODEL_RESULTS_DIR, MODELS_DIR, NOTEBOOKS_DIR,
    REPORTS_DIR, TABLE_DIR, TARGET_COL
)
from src.data.loader import load_dataset, load_uci_metadata


def test_dataset_integrity():
    df = load_dataset(DATA_PATH)
    assert df.shape == (253680, 22)
    assert int(df.isnull().sum().sum()) == 0
    assert int(df.duplicated().sum()) == 24206
    vc = df[TARGET_COL].value_counts().sort_index()
    assert int(vc[0]) == 218334
    assert int(vc[1]) == 35346
    for col in ALL_FEATURES:
        assert col in df.columns


def test_uci_metadata_loads():
    meta = load_uci_metadata(META_PATH)
    assert meta["uci_id"] == 891
    assert meta["num_instances"] == 253680


def test_tables_and_excel_exist():
    expected_tables = [
        "table01_dataset_profile.csv",
        "table02_numerical_descriptive.csv",
        "table03_categorical_distribution.csv",
        "table04_stratified_comparison.csv",
        "table05_chi_square_cramers_v.csv",
        "table06_numerical_group_tests.csv",
        "table07_logistic_regression.csv",
        "table08_adjusted_odds_ratios.csv",
        "table09_ml_configuration.csv",
        "table10_ml_performance.csv",
        "table11_cross_validation.csv",
        "table12_feature_importance.csv",
        "table13_model_calibration.csv",
        "Research_Tables.xlsx",
    ]
    for fname in expected_tables:
        p = TABLE_DIR / fname
        assert p.exists(), f"Missing table: {p}"
        assert p.stat().st_size > 0

    tex_files = list(LATEX_DIR.glob("*.tex"))
    assert len(tex_files) >= 13


def test_figures_exist_all_formats():
    pngs = list(FIG_PNG_DIR.glob("fig*.png"))
    pdfs = list(FIG_PDF_DIR.glob("fig*.pdf"))
    svgs = list(FIG_SVG_DIR.glob("fig*.svg"))
    assert len(pngs) == 15
    assert len(pdfs) == 15
    assert len(svgs) == 15


def test_models_and_results():
    for mname in ["logistic_regression.joblib", "decision_tree.joblib", "random_forest.joblib", "xgboost.joblib"]:
        mdl = joblib.load(MODELS_DIR / mname)
        assert hasattr(mdl, "predict_proba")

    comp = pd.read_csv(MODEL_RESULTS_DIR / "model_comparison.csv")
    assert len(comp) == 4
    assert (comp["Test_ROC_AUC"] > 0.80).all()

    with open(MODEL_RESULTS_DIR / "logistic_regression_fit.json", "r", encoding="utf-8") as f:
        fit = json.load(f)
    assert fit["n_obs"] == 253680
    assert fit["max_vif"] < 5.0


def test_reports_notebooks_and_app():
    from docx import Document
    docx_p = REPORTS_DIR / "Diabetes_Research_Report_Academic.docx"
    pdf_p = REPORTS_DIR / "Diabetes_Research_Report_Academic.pdf"
    assert docx_p.exists() and docx_p.stat().st_size > 10000
    assert pdf_p.exists() and pdf_p.stat().st_size > 10000
    d = Document(docx_p)
    assert len(d.paragraphs) > 20

    nbs = sorted(NOTEBOOKS_DIR.glob("0*.ipynb"))
    assert len(nbs) == 7
    for nb in nbs:
        data = json.loads(nb.read_text(encoding="utf-8"))
        has_outputs = any(c.get("outputs") for c in data["cells"] if c["cell_type"] == "code")
        assert has_outputs, f"Notebook has no outputs: {nb.name}"

    assert (BASE_DIR / "app.py").exists()
    assert (BASE_DIR / "PROJECT_AUDIT_REPORT.md").exists()
