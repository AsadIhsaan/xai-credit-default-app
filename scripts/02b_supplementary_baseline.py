"""Supplementary, for the accuracy-vs-interpretability discussion only (Ch. 19 §2.3, Rudin 2019).

Question: does a better-specified *interpretable* model close the gap to the black box?
Logistic regression with the six repayment-status codes one-hot encoded (so it can learn
the jump at "2 months late" seen in EDA). Training data only, the same 5 CV folds as
02_train.py. The test set is NOT used, and this model is not a deployment candidate.
Run: python scripts/02b_supplementary_baseline.py
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL, CV_FOLDS, FEATURES, RANDOM_STATE, RESULTS, TARGET, TEST_SIZE
from src.data import clean, load_raw

df, _ = clean(load_raw())
X, y = df[FEATURES], df[TARGET]
idx_train, _ = train_test_split(df.index, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
Xtr, ytr = X.loc[idx_train], y.loc[idx_train]

pay = [f"PAY_{i}" for i in range(1, 7)]
num = [f for f in FEATURES if f not in CATEGORICAL + pay]
pipe = Pipeline([
    ("prep", ColumnTransformer([("num", StandardScaler(), num),
                                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL + pay)])),
    ("model", LogisticRegression(max_iter=3000)),
])
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
gs = GridSearchCV(pipe, {"model__C": [0.01, 0.1, 1.0, 10.0]}, scoring="roc_auc", cv=cv, n_jobs=-1)
gs.fit(Xtr, ytr)
out = {"model": "logistic_regression_pay_status_onehot", "best_params": gs.best_params_,
       "cv_roc_auc_mean": float(gs.best_score_),
       "cv_roc_auc_std": float(gs.cv_results_["std_test_score"][gs.best_index_]),
       "note": "training-data CV only; test set not used; not a deployment candidate"}
(RESULTS / "experiments" / "supplementary_logreg_onehot_pay.json").write_text(json.dumps(out, indent=2))
print(out)
