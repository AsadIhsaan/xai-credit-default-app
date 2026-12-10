"""Field-level validation of one user-entered observation.

Hard limits -> error (prediction is blocked).
Outside the range seen in training data -> warning (prediction allowed, flagged as extrapolation).
"""
import math

import pandas as pd

from .config import EDUCATION_LABELS, FEATURES, MARRIAGE_LABELS, PAY_STATUS_LABELS, pretty_name

HARD_BOUNDS = {
    "LIMIT_BAL": (1_000, 10_000_000),
    "AGE": (18, 100),
    **{f"PAY_{i}": (-2, 8) for i in range(1, 7)},
    **{f"BILL_AMT{i}": (-1_000_000, 10_000_000) for i in range(1, 7)},
    **{f"PAY_AMT{i}": (0, 10_000_000) for i in range(1, 7)},
}
ALLOWED = {
    "EDUCATION": set(EDUCATION_LABELS),
    "MARRIAGE": set(MARRIAGE_LABELS),
    **{f"PAY_{i}": set(PAY_STATUS_LABELS) for i in range(1, 7)},
}


def validate(values: dict, schema: dict | None = None):
    """Return (one-row DataFrame or None, errors {feature: msg}, warnings {feature: msg})."""
    errors, warnings, clean = {}, {}, {}
    for f in FEATURES:
        v = values.get(f)
        name = pretty_name(f)
        if v is None or (isinstance(v, str) and not v.strip()):
            errors[f] = f"{name} is required."
            continue
        try:
            num = float(v)
        except (TypeError, ValueError):
            errors[f] = f"{name} must be a number."
            continue
        if math.isnan(num) or math.isinf(num):
            errors[f] = f"{name} must be a finite number."
            continue
        if not float(num).is_integer():
            errors[f] = f"{name} must be a whole number."
            continue
        num = int(num)
        if f in ALLOWED and num not in ALLOWED[f]:
            errors[f] = f"{name} has an invalid option ({num})."
            continue
        if f in HARD_BOUNDS:
            lo, hi = HARD_BOUNDS[f]
            if not lo <= num <= hi:
                errors[f] = f"{name} must be between {lo:,} and {hi:,}."
                continue
        if schema and f in schema.get("train_range", {}):
            lo, hi = schema["train_range"][f]
            if not lo <= num <= hi:
                warnings[f] = (f"{name} = {num:,} is outside the training range "
                               f"({lo:,} to {hi:,}); the prediction is an extrapolation.")
        clean[f] = num
    if errors:
        return None, errors, warnings
    return pd.DataFrame([clean])[FEATURES], errors, warnings
