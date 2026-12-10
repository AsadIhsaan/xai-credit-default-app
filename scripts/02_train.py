"""Split, tune (5-fold CV on training data only), select, evaluate once on the test set,
and save every artifact the app needs. Run: python scripts/02_train.py
"""
import json
import platform
import warnings
warnings.filterwarnings("ignore", message=".*C. was deprecated.*", category=FutureWarning)  # sklearn 1.10 naming notice
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
import shap
import lime
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from src.config import (ARTIFACTS, BACKGROUND_SIZE_LIME, BACKGROUND_SIZE_SHAP, CATEGORICAL,
                        CV_FOLDS, EDUCATION_LABELS, FEATURES, FIGURES, LIME_NUM_SAMPLES,
                        LIME_SEED, MARRIAGE_LABELS, PAY_STATUS_LABELS, RANDOM_STATE, RESULTS,
                        TARGET, TEST_SIZE, THRESHOLD, pretty_name)
from src.data import UCI_URL, clean, load_raw
from src.modeling import make_pipelines
from src.validation import HARD_BOUNDS

EXP = RESULTS / "experiments"
for d in (EXP, FIGURES, ARTIFACTS):
    d.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# ------------------------------------------------------------------ data + split
df, clean_log = clean(load_raw())
X, y = df[FEATURES], df[TARGET]
idx_train, idx_test = train_test_split(df.index, test_size=TEST_SIZE, stratify=y,
                                       random_state=RANDOM_STATE)
X_train, X_test, y_train, y_test = X.loc[idx_train], X.loc[idx_test], y.loc[idx_train], y.loc[idx_test]
pd.Series(sorted(idx_test), name="row").to_csv(EXP / "test_row_ids.csv", index=False)
split_info = {"n_train": len(idx_train), "n_test": len(idx_test),
              "train_positive_rate": float(y_train.mean()), "test_positive_rate": float(y_test.mean())}
print("split:", split_info)

# ------------------------------------------------------------------ tuning (training data only)
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "neg_log_loss": "neg_log_loss",
           "f1": "f1", "balanced_accuracy": "balanced_accuracy"}
searches, summary_rows = {}, []
for name, (pipe, grid) in make_pipelines().items():
    t = time.time()
    gs = GridSearchCV(pipe, grid, scoring=scoring, refit="roc_auc", cv=cv, n_jobs=1 if name != "logistic_regression" else -1,
                      return_train_score=True)
    gs.fit(X_train, y_train)
    searches[name] = gs
    res = pd.DataFrame(gs.cv_results_)
    keep = ["params"] + [c for c in res.columns if c.startswith(("mean_test_", "std_test_", "mean_train_roc", "rank_test_roc"))] + ["mean_fit_time"]
    res[keep].sort_values("rank_test_roc_auc").to_csv(EXP / f"cv_results_{name}.csv", index=False)
    b = gs.best_index_
    summary_rows.append({
        "model": name, "n_configs": len(res), "best_params": json.dumps(gs.best_params_),
        "cv_roc_auc_mean": res.loc[b, "mean_test_roc_auc"], "cv_roc_auc_std": res.loc[b, "std_test_roc_auc"],
        "cv_pr_auc_mean": res.loc[b, "mean_test_pr_auc"], "cv_log_loss_mean": -res.loc[b, "mean_test_neg_log_loss"],
        "cv_f1_mean": res.loc[b, "mean_test_f1"], "cv_bal_acc_mean": res.loc[b, "mean_test_balanced_accuracy"],
        "train_roc_auc_mean": res.loc[b, "mean_train_roc_auc"], "search_seconds": round(time.time() - t, 1),
    })
    print(f"{name}: best CV ROC-AUC {res.loc[b,'mean_test_roc_auc']:.4f} ± {res.loc[b,'std_test_roc_auc']:.4f}  {gs.best_params_}")
cv_summary = pd.DataFrame(summary_rows)
cv_summary.to_csv(EXP / "cv_summary.csv", index=False)

# ------------------------------------------------------------------ selection rule (fixed before looking at test)
SELECTION_RULE = ("Deploy the black-box family (random_forest or xgboost) with the highest mean 5-fold CV "
                  "ROC-AUC on the training data; ROC-AUC is threshold-free and suits the 22% positive rate. "
                  "Logistic regression is the interpretable baseline and is not eligible for deployment "
                  "(the assignment requires a black-box model).")
bb = cv_summary[cv_summary.model != "logistic_regression"].sort_values("cv_roc_auc_mean", ascending=False)
final_name = bb.iloc[0]["model"]
gap_cv = float(bb.iloc[0]["cv_roc_auc_mean"] - cv_summary.set_index("model").loc["logistic_regression", "cv_roc_auc_mean"])
selection = {"rule": SELECTION_RULE, "selected": final_name,
             "selected_before_test_evaluation": True,
             "cv_auc_gain_over_logistic_regression": gap_cv,
             "runner_up": bb.iloc[1]["model"],
             "cv_auc_gap_to_runner_up": float(bb.iloc[0]["cv_roc_auc_mean"] - bb.iloc[1]["cv_roc_auc_mean"])}
(EXP / "model_selection.json").write_text(json.dumps(selection, indent=2))
print("selected:", final_name)

# ------------------------------------------------------------------ held-out test evaluation (once)
def metrics(y_true, p):
    yhat = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yhat).ravel()
    return {"roc_auc": roc_auc_score(y_true, p), "pr_auc": average_precision_score(y_true, p),
            "log_loss": log_loss(y_true, p), "brier": brier_score_loss(y_true, p),
            "accuracy": accuracy_score(y_true, yhat), "balanced_accuracy": balanced_accuracy_score(y_true, yhat),
            "precision": precision_score(y_true, yhat, zero_division=0), "recall": recall_score(y_true, yhat),
            "f1": f1_score(y_true, yhat), "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}

test_probs = {n: gs.best_estimator_.predict_proba(X_test)[:, 1] for n, gs in searches.items()}
test_metrics = {n: metrics(y_test, p) for n, p in test_probs.items()}
test_metrics["_majority_class_accuracy"] = float(1 - y_test.mean())
test_metrics["_threshold"] = THRESHOLD
(EXP / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
rows = [{"model": n, **{k: v for k, v in m.items() if k != "confusion_matrix"}, **m["confusion_matrix"]}
        for n, m in test_metrics.items() if not n.startswith("_")]
pd.DataFrame(rows).round(4).to_csv(EXP / "test_metrics.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string())

# plots: ROC + PR + confusion matrices
colors = {"logistic_regression": "#4C78A8", "random_forest": "#54A24B", "xgboost": "#E45756"}
styles = {"logistic_regression": "--", "random_forest": ":", "xgboost": "-"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for n, p in test_probs.items():
    fpr, tpr, _ = roc_curve(y_test, p); pr, rc, _ = precision_recall_curve(y_test, p)
    axes[0].plot(fpr, tpr, styles[n], color=colors[n], label=f"{n} (AUC {test_metrics[n]['roc_auc']:.3f})")
    axes[1].plot(rc, pr, styles[n], color=colors[n], label=f"{n} (AP {test_metrics[n]['pr_auc']:.3f})")
axes[0].plot([0, 1], [0, 1], color="grey", lw=0.8); axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].set_title("ROC (held-out test)")
axes[1].axhline(y_test.mean(), color="grey", lw=0.8); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision-recall (held-out test)")
for a in axes: a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIGURES / "test_roc_pr.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for a, n in zip(axes, test_probs):
    cm = test_metrics[n]["confusion_matrix"]; mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    a.imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{mat[i, j]:,}", ha="center", va="center", color="black" if mat[i, j] < mat.max() * 0.6 else "white")
    a.set_xticks([0, 1]); a.set_xticklabels(["pred 0", "pred 1"]); a.set_yticks([0, 1]); a.set_yticklabels(["true 0", "true 1"])
    a.set_title(n, fontsize=10)
fig.suptitle(f"Confusion matrices, held-out test, threshold {THRESHOLD}"); fig.tight_layout()
fig.savefig(FIGURES / "test_confusion_matrices.png", dpi=150); plt.close(fig)

# interpretable baseline: logistic regression coefficients (standardised numeric inputs)
lr = searches["logistic_regression"].best_estimator_
coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out()).sort_values()
coef.to_csv(EXP / "logreg_coefficients.csv", header=["coef_log_odds"])
fig, ax = plt.subplots(figsize=(6, 7))
ax.barh(coef.index, coef.values, color=["#4C78A8" if v < 0 else "#E45756" for v in coef.values])
ax.axvline(0, color="black", lw=0.8); ax.set_xlabel("coefficient (log-odds per 1 SD / per category)")
ax.set_title("Interpretable baseline: logistic regression"); fig.tight_layout()
fig.savefig(FIGURES / "logreg_coefficients.png", dpi=150); plt.close(fig)

# group-outcome audit by SEX (not a model input) on the test set, final model
sex = df.loc[idx_test, "SEX"].map({1: "male", 2: "female"})
p_final = test_probs[final_name]; yhat = (p_final >= THRESHOLD).astype(int)
audit = []
for g in ["male", "female"]:
    m = (sex == g).values
    yt, yp = y_test.values[m], yhat[m]
    audit.append({"group": g, "n": int(m.sum()), "actual_default_rate": float(yt.mean()),
                  "mean_predicted_prob": float(p_final[m].mean()), "predicted_positive_rate": float(yp.mean()),
                  "true_positive_rate": float(yp[yt == 1].mean()), "false_positive_rate": float(yp[yt == 0].mean()),
                  "roc_auc": float(roc_auc_score(yt, p_final[m]))})
pd.DataFrame(audit).round(4).to_csv(EXP / "group_audit_sex.csv", index=False)

# ------------------------------------------------------------------ artifacts for the app
final_pipe = searches[final_name].best_estimator_
joblib.dump(final_pipe, ARTIFACTS / "model_pipeline.joblib", compress=3)  # compressed: same model, smaller file
joblib.dump(lr, EXP / "baseline_logreg.joblib")

rng = np.random.default_rng(RANDOM_STATE)
bg_idx = rng.choice(np.asarray(idx_train), size=BACKGROUND_SIZE_LIME, replace=False)
X.loc[bg_idx].to_csv(ARTIFACTS / "background_train.csv", index=False)

train_range = {f: [int(X_train[f].min()), int(X_train[f].max())] for f in FEATURES}
schema = {
    "features": FEATURES, "categorical": CATEGORICAL, "target": TARGET,
    "positive_class": {"index": 1, "meaning": "default next month"},
    "pretty_names": {f: pretty_name(f) for f in FEATURES},
    "education_labels": EDUCATION_LABELS, "marriage_labels": MARRIAGE_LABELS,
    "pay_status_labels": PAY_STATUS_LABELS, "hard_bounds": HARD_BOUNDS,
    "train_range": train_range, "train_median": {f: float(X_train[f].median()) for f in FEATURES},
    "dataset": {"name": "Default of Credit Card Clients (UCI id 350)", "url": UCI_URL, "license": "CC BY 4.0"},
}
(ARTIFACTS / "feature_schema.json").write_text(json.dumps(schema, indent=2))
explainer_config = {
    "explained_output": "predict_proba[:, 1] = probability of default (positive class), probability scale",
    "threshold": THRESHOLD,
    "lime": {"discretize_continuous": False, "sample_around_instance": True,
             "kernel_width": "0.75*sqrt(22) = %.4f (package default)" % (0.75 * np.sqrt(len(FEATURES))),
             "num_samples": LIME_NUM_SAMPLES, "default_seed": LIME_SEED, "surrogate": "Ridge(alpha=1), lime default",
             "categorical_features": CATEGORICAL},
    "shap": {"explainer": "TreeExplainer", "feature_perturbation": "interventional",
             "model_output": "probability", "one_hot_aggregation": "sum of encoded-column SHAP values per original feature"},
    "background_size_lime": BACKGROUND_SIZE_LIME, "background_size_shap": BACKGROUND_SIZE_SHAP,
    "background_source": f"random training rows (seed {RANDOM_STATE}); first {BACKGROUND_SIZE_SHAP} used for SHAP",
}
(ARTIFACTS / "explainer_config.json").write_text(json.dumps(explainer_config, indent=2))

# example profiles: real TRAINING rows (not test) closest to low / medium / high predicted risk
p_train = final_pipe.predict_proba(X_train)[:, 1]
examples = {}
for label, target_p in [("Low risk", 0.08), ("Borderline", 0.45), ("High risk", 0.80)]:
    i = int(np.argmin(np.abs(p_train - target_p)))
    row = X_train.iloc[i]
    examples[label] = {f: int(row[f]) for f in FEATURES}
(ARTIFACTS / "examples.json").write_text(json.dumps(examples, indent=2))

run_info = {"seconds": round(time.time() - t0, 1), "python": platform.python_version(),
            "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "shap": shap.__version__,
            "lime": getattr(lime, "__version__", "0.2.0.1"), "clean_log": clean_log, "split": split_info,
            "random_state": RANDOM_STATE, "cv_folds": CV_FOLDS, "final_model": final_name}
(EXP / "run_info.json").write_text(json.dumps(run_info, indent=2))
print("done in", run_info["seconds"], "s")
