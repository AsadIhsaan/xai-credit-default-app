"""Loading and cleaning the UCI 'Default of Credit Card Clients' dataset."""
import zipfile
from io import BytesIO

import pandas as pd

from .config import DATA_RAW, FEATURES, TARGET, TARGET_RAW

UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"


def _find_raw_file():
    for pattern in ("*.xls", "*.xlsx", "*.zip"):
        hits = sorted(DATA_RAW.glob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"No dataset file in {DATA_RAW}. Download {UCI_URL} and place the zip "
        "(or the .xls inside it) in data/raw/."
    )


def load_raw() -> pd.DataFrame:
    """Read the original UCI file (header is on the second row of the sheet)."""
    path = _find_raw_file()
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.lower().endswith((".xls", ".xlsx"))][0]
            df = pd.read_excel(BytesIO(z.read(name)), header=1)
    else:
        df = pd.read_excel(path, header=1)
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the cleaned frame (FEATURES + SEX for audit + TARGET) and a log of what changed."""
    log = {"raw_rows": int(len(df)), "raw_columns": list(map(str, df.columns))}
    df = df.rename(columns={"PAY_0": "PAY_1", TARGET_RAW: TARGET}).copy()

    # Undocumented category codes are merged into 'Other' (documented codes: EDUCATION 1-4, MARRIAGE 1-3)
    log["education_undocumented_codes"] = int((~df["EDUCATION"].isin([1, 2, 3, 4])).sum())
    log["marriage_undocumented_codes"] = int((~df["MARRIAGE"].isin([1, 2, 3])).sum())
    df.loc[~df["EDUCATION"].isin([1, 2, 3, 4]), "EDUCATION"] = 4
    df.loc[~df["MARRIAGE"].isin([1, 2, 3]), "MARRIAGE"] = 3

    log["missing_values_total"] = int(df[FEATURES + [TARGET]].isna().sum().sum())

    # Exact duplicates (ignoring the ID) are removed before splitting, so the same
    # customer profile cannot appear in both training and test data.
    cols = FEATURES + ["SEX", TARGET]
    dup_mask = df.duplicated(subset=cols, keep="first")
    log["duplicate_rows_removed"] = int(dup_mask.sum())
    df = df.loc[~dup_mask, cols].reset_index(drop=True)
    log["clean_rows"] = int(len(df))
    log["n_features"] = len(FEATURES)
    log["positive_rate"] = float(df[TARGET].mean())
    return df, log
