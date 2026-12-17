"""Centralized configuration, paths, and variable metadata for the Diabetes Research Platform."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "dataset.csv"
META_PATH = DATA_DIR / "uci_metadata.json"

OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
LATEX_DIR = TABLE_DIR / "latex"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_PNG_DIR = FIG_DIR / "png"
FIG_PDF_DIR = FIG_DIR / "pdf"
FIG_SVG_DIR = FIG_DIR / "svg"
MODEL_RESULTS_DIR = OUTPUT_DIR / "model_results"
LOG_DIR = OUTPUT_DIR / "logs"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
ASSETS_DIR = BASE_DIR / "assets"

RANDOM_STATE = 42
TEST_SIZE = 0.20
ALPHA = 0.05
TARGET_COL = "Diabetes_binary"

BINARY_VARS = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"
]
ORDINAL_VARS = ["GenHlth", "Age", "Education", "Income"]
NUMERICAL_VARS = ["BMI", "MentHlth", "PhysHlth"]
CATEGORICAL_VARS = BINARY_VARS + ORDINAL_VARS
ALL_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
]

AGE_LABELS = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44",
    6: "45-49", 7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69",
    11: "70-74", 12: "75-79", 13: "80+"
}
GENHLTH_LABELS = {1: "Excellent", 2: "Very Good", 3: "Good", 4: "Fair", 5: "Poor"}
EDU_LABELS = {
    1: "Never attended/K", 2: "Grades 1-8", 3: "Grades 9-11",
    4: "High school/GED", 5: "Some college", 6: "College 4+ yrs"
}
INCOME_LABELS = {
    1: "<$10k", 2: "$10k-<$15k", 3: "$15k-<$20k", 4: "$20k-<$25k",
    5: "$25k-<$35k", 6: "$35k-<$50k", 7: "$50k-<$75k", 8: ">=$75k"
}

VAR_META = {
    "Diabetes_binary": {"label": "Diabetes / Prediabetes Status", "type": "Binary Target", "units": "0=No, 1=Prediabetes/Diabetes", "ref": "0 (No diabetes)"},
    "HighBP": {"label": "High Blood Pressure", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (No high BP)"},
    "HighChol": {"label": "High Cholesterol", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (No high cholesterol)"},
    "CholCheck": {"label": "Cholesterol Check (Past 5 Yrs)", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (No check)"},
    "BMI": {"label": "Body Mass Index (BMI)", "type": "Numerical (Continuous/Int)", "units": "kg/m^2", "ref": "Per 1 kg/m^2 increase"},
    "Smoker": {"label": "Lifetime Smoking (>=100 Cigarettes)", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (Non-smoker)"},
    "Stroke": {"label": "History of Stroke", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (No stroke)"},
    "HeartDiseaseorAttack": {"label": "CHD or Myocardial Infarction", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (No CHD/MI)"},
    "PhysActivity": {"label": "Leisure-Time Physical Activity (30d)", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (Inactive)"},
    "Fruits": {"label": "Daily Fruit Consumption (>=1/day)", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (<1/day)"},
    "Veggies": {"label": "Daily Vegetable Consumption (>=1/day)", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (<1/day)"},
    "HvyAlcoholConsump": {"label": "Heavy Alcohol Consumption", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (Not heavy drinker)"},
    "AnyHealthcare": {"label": "Any Healthcare Coverage", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (Uninsured)"},
    "NoDocbcCost": {"label": "Skipped Doctor Due to Cost (12m)", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (No cost barrier)"},
    "GenHlth": {"label": "Self-Rated General Health", "type": "Ordinal (1-5)", "units": "1=Excellent to 5=Poor", "ref": "Per 1-unit worsening"},
    "MentHlth": {"label": "Poor Mental Health Days (Past 30d)", "type": "Numerical (Discrete)", "units": "days (0-30)", "ref": "Per 1-day increase"},
    "PhysHlth": {"label": "Poor Physical Health Days (Past 30d)", "type": "Numerical (Discrete)", "units": "days (0-30)", "ref": "Per 1-day increase"},
    "DiffWalk": {"label": "Difficulty Walking / Climbing Stairs", "type": "Binary", "units": "0=No, 1=Yes", "ref": "0 (No difficulty)"},
    "Sex": {"label": "Biological Sex", "type": "Binary", "units": "0=Female, 1=Male", "ref": "0 (Female)"},
    "Age": {"label": "Age Category (13 Ordinal Levels)", "type": "Ordinal (1-13)", "units": "1=18-24 to 13=80+", "ref": "Per 1-category increase"},
    "Education": {"label": "Education Level", "type": "Ordinal (1-6)", "units": "1=None/K to 6=College 4+y", "ref": "Per 1-level increase"},
    "Income": {"label": "Annual Household Income", "type": "Ordinal (1-8)", "units": "1=<$10k to 8=>=$75k", "ref": "Per 1-level increase"},
}


def ensure_directories():
    for d in [
        TABLE_DIR, LATEX_DIR, FIG_DIR, FIG_PNG_DIR, FIG_PDF_DIR, FIG_SVG_DIR,
        MODEL_RESULTS_DIR, LOG_DIR, MODELS_DIR, REPORTS_DIR, ASSETS_DIR
    ]:
        d.mkdir(parents=True, exist_ok=True)
