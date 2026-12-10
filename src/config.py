"""Central configuration: paths, seeds, feature schema.

Everything that the training script, the evaluation script and the Streamlit app
must agree on lives here, so that one observation is treated identically everywhere.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

RANDOM_STATE = 42          # split, CV folds, models
TEST_SIZE = 0.20           # stratified hold-out
CV_FOLDS = 5
EVAL_SEED = 2026           # draw of the 50 test observations for explanation evaluation
N_EVAL_PRIMARY = 30
N_EVAL_TOTAL = 50
BACKGROUND_SIZE_LIME = 2000  # training rows used for LIME's feature statistics
BACKGROUND_SIZE_SHAP = 100   # training rows used as SHAP interventional background (shap subsamples anything above 100)
LIME_NUM_SAMPLES = 5000
LIME_SEED = 0              # seed used by the app and the main evaluation
STABILITY_SEEDS = [0, 1, 2, 3, 4]
THRESHOLD = 0.5            # decision threshold for the predicted label

TARGET = "default"
TARGET_RAW = "default payment next month"

MONTHS = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"]  # index 1..6 in the dataset

CATEGORICAL = ["EDUCATION", "MARRIAGE"]
NUMERIC = (
    ["LIMIT_BAL", "AGE"]
    + [f"PAY_{i}" for i in range(1, 7)]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)
FEATURES = ["LIMIT_BAL", "EDUCATION", "MARRIAGE", "AGE"] + NUMERIC[2:]

# Excluded columns and why (recorded in the report)
EXCLUDED = {
    "ID": "row identifier, no predictive meaning",
    "SEX": "protected attribute; excluded from the model, kept only for a group-outcome audit",
}

EDUCATION_LABELS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MARRIAGE_LABELS = {1: "Married", 2: "Single", 3: "Other"}
PAY_STATUS_LABELS = {
    -2: "No credit used",
    -1: "Paid in full",
    0: "Revolving (minimum paid)",
    1: "1 month late",
    2: "2 months late",
    3: "3 months late",
    4: "4 months late",
    5: "5 months late",
    6: "6 months late",
    7: "7 months late",
    8: "8+ months late",
}


def pretty_name(f: str) -> str:
    """Human-readable label for an original feature."""
    if f == "LIMIT_BAL":
        return "Credit limit"
    if f == "EDUCATION":
        return "Education"
    if f == "MARRIAGE":
        return "Marital status"
    if f == "AGE":
        return "Age"
    if f.startswith("PAY_AMT"):
        return f"Amount paid ({MONTHS[int(f[-1]) - 1]})"
    if f.startswith("PAY_"):
        return f"Repayment status ({MONTHS[int(f[-1]) - 1]})"
    if f.startswith("BILL_AMT"):
        return f"Bill amount ({MONTHS[int(f[-1]) - 1]})"
    return f
