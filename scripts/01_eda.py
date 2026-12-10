"""Exploratory data analysis. Run: python -m scripts.01_eda  (or python scripts/01_eda.py)

EDA is run on the full cleaned data only for descriptive checks (class balance,
missing values, duplicates, ranges). No modelling decision here uses the test set's
labels; the split itself happens in 02_train.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import FEATURES, FIGURES, RESULTS, TARGET, pretty_name
from src.data import clean, load_raw

FIGURES.mkdir(parents=True, exist_ok=True)
raw = load_raw()
df, log = clean(raw)

summary = {
    **log,
    "class_counts": df[TARGET].value_counts().sort_index().to_dict(),
    "describe": df[FEATURES].describe().round(2).to_dict(),
    "point_biserial_corr_with_target": df[FEATURES].corrwith(df[TARGET]).round(3).to_dict(),
    "share_negative_bill_amt1": float((df["BILL_AMT1"] < 0).mean()),
    "pay_status_value_counts_PAY_1": df["PAY_1"].value_counts().sort_index().to_dict(),
}
(RESULTS / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))

# 1. class balance
fig, ax = plt.subplots(figsize=(4.5, 3.2))
counts = df[TARGET].value_counts().sort_index()
ax.bar(["No default (0)", "Default (1)"], counts.values, color=["#4C78A8", "#E45756"])
for i, c in enumerate(counts.values):
    ax.text(i, c, f"{c:,}\n({c/len(df):.1%})", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("customers"); ax.set_title("Target class balance")
ax.set_ylim(0, counts.max() * 1.25); fig.tight_layout()
fig.savefig(FIGURES / "eda_class_balance.png", dpi=150); plt.close(fig)

# 2. numeric distributions by class (log scale for money)
cols = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for ax, c in zip(axes, cols):
    for y, color in [(0, "#4C78A8"), (1, "#E45756")]:
        v = df.loc[df[TARGET] == y, c]
        if c in ("BILL_AMT1", "PAY_AMT1"):
            v = np.sign(v) * np.log10(1 + v.abs())
        ax.hist(v, bins=40, alpha=0.55, density=True, color=color, label=f"y={y}")
    ax.set_title(pretty_name(c) + (" (signed log10)" if c in ("BILL_AMT1", "PAY_AMT1") else ""), fontsize=9)
axes[0].legend(); fig.tight_layout()
fig.savefig(FIGURES / "eda_distributions.png", dpi=150); plt.close(fig)

# 3. repayment status vs default rate
fig, ax = plt.subplots(figsize=(6, 3.2))
rate = df.groupby("PAY_1")[TARGET].agg(["mean", "size"])
ax.bar(rate.index.astype(str), rate["mean"], color="#E45756")
for x, (m, n) in zip(range(len(rate)), rate.values):
    ax.text(x, m, f"n={int(n)}", ha="center", va="bottom", fontsize=7)
ax.set_xlabel("Sep repayment status (−2 no use, −1 paid, 0 revolving, k = months late)", fontsize=8)
ax.set_ylabel("default rate"); ax.set_title("Default rate by most recent repayment status")
fig.tight_layout(); fig.savefig(FIGURES / "eda_pay1_default_rate.png", dpi=150); plt.close(fig)

# 4. correlation heatmap
corr = df[FEATURES].corr()
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels(FEATURES, rotation=90, fontsize=7)
ax.set_yticks(range(len(FEATURES))); ax.set_yticklabels(FEATURES, fontsize=7)
fig.colorbar(im, shrink=0.8); ax.set_title("Feature correlations (Pearson)")
fig.tight_layout(); fig.savefig(FIGURES / "eda_correlation.png", dpi=150); plt.close(fig)

print(json.dumps({k: summary[k] for k in ["raw_rows", "clean_rows", "n_features",
      "duplicate_rows_removed", "missing_values_total", "positive_rate",
      "education_undocumented_codes", "marriage_undocumented_codes", "class_counts"]}, indent=2, default=str))
print("max |corr| between BILL_AMT columns:",
      round(corr.loc[[f"BILL_AMT{i}" for i in range(1, 7)], [f"BILL_AMT{i}" for i in range(1, 7)]].values[np.triu_indices(6, 1)].min(), 3), "(min of pairwise)")
