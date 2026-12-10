"""Post-hoc investigation of the three representative cases (assignment §3: "investigate the
possible reasons"). This does NOT change the deployed model or explainer settings and does
not alter any number in results/explanations/summary.json -- it only probes why the
diagnostics look the way they do.

1. ICE curves (Ch. 19 §2.10): vary one feature over its range for the case, keep the rest fixed,
   and ask the black box. Shows flat regions / steps that a straight line (LIME) cannot follow.
2. Kernel-width sensitivity (Ch. 19 §2.12): LIME R^2 for the same case at several zone sizes.
3. Reference check (Ch. 20 §2.7): for features whose LIME and SHAP signs differ, compare the
   customer's value with the background average (SHAP's reference).
Run: python scripts/04_investigate_cases.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from src.config import CATEGORICAL, FEATURES, FIGURES, LIME_NUM_SAMPLES, RESULTS, pretty_name
from src.explain import KERNEL_WIDTH, CreditExplainer

OUT = RESULTS / "explanations"
cases = json.loads((OUT / "cases.json").read_text())
ex = CreditExplainer()
bg_mean = ex.bg_shap.mean()

report = {}
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for ax, (name, c) in zip(axes, cases.items()):
    x = pd.DataFrame([c["x"]])[FEATURES]
    info = {"row_id": c["row_id"], "p_default": c["p_default"]}

    # 1. ICE for the SHAP top feature and the LIME top feature
    feats = list(dict.fromkeys([c["top3_shap"].split("|")[0], c["top3_lime"].split("|")[0]]))
    ice = {}
    for f in feats:
        if f in CATEGORICAL:
            grid = sorted(ex.bg_lime[f].unique())
        elif f.startswith("PAY_") and not f.startswith("PAY_AMT"):
            grid = list(range(-2, 9))
        else:
            grid = list(np.linspace(ex.bg_lime[f].quantile(0.02), ex.bg_lime[f].quantile(0.98), 25))
        Xg = pd.concat([x] * len(grid), ignore_index=True)
        Xg[f] = grid
        p = ex.predict_proba(Xg)[:, 1]
        ice[f] = {"grid": [float(g) for g in grid], "p": [float(v) for v in p], "x_value": int(c["x"][f])}
        if f.startswith("PAY_") and not f.startswith("PAY_AMT"):
            ax.plot(grid, p, marker="o", ms=3, label=pretty_name(f))
            ax.axvline(c["x"][f], color="grey", ls=":", lw=1)
    info["ice"] = ice
    ax.set_title(f"{name.split('_')[0]} (row {c['row_id']}), p = {c['p_default']:.2f}", fontsize=9)
    ax.set_xlabel("repayment status code (dotted = this customer)", fontsize=8)
    ax.legend(fontsize=7)

    # 2. LIME R^2 at several kernel widths (same seed, same samples count)
    r2 = {}
    for kw in [1.0, 2.0, round(KERNEL_WIDTH, 2), 6.0]:
        lx = LimeTabularExplainer(ex.bg_lime.values.astype(float), feature_names=FEATURES,
                                  categorical_features=[FEATURES.index(k) for k in CATEGORICAL],
                                  mode="classification", discretize_continuous=False,
                                  sample_around_instance=True, kernel_width=kw, random_state=0)
        e = lx.explain_instance(x.iloc[0].values.astype(float), ex._predict_fn, labels=(1,),
                                num_features=len(FEATURES), num_samples=LIME_NUM_SAMPLES)
        top = sorted(FEATURES, key=lambda f: -abs(dict((FEATURES[i], w) for i, w in e.as_map()[1])[f]))[:3]
        r2[str(kw)] = {"r2": float(e.score), "top3": top}
    info["lime_r2_by_kernel_width"] = r2

    # 3. sign mismatches among shared top-3 features vs background mean
    mism = []
    for f in c["shared"].split("|") if c["shared"] else []:
        lw, sv = c["lime_weights"][f], c["shap_values"][f]
        if np.sign(lw) != np.sign(sv):
            mism.append({"feature": f, "lime_weight": lw, "shap_value": sv, "x_value": c["x"][f],
                         "background_mean": float(bg_mean[f])})
    info["sign_mismatches"] = mism
    info["lime_categorical_weights"] = {k: c["lime_weights"][k] for k in CATEGORICAL}
    report[name] = info

axes[0].set_ylabel("model P(default)")
fig.suptitle("ICE curves: the model's prediction as one repayment status changes, all else fixed", fontsize=10)
fig.tight_layout(); fig.savefig(FIGURES / "case_ice_curves.png", dpi=150); plt.close(fig)
(OUT / "case_investigation.json").write_text(json.dumps(report, indent=2, default=float))
for k, v in report.items():
    print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "ice"}, default=float))
    for f, d in v["ice"].items():
        print("   ICE", f, "x=", d["x_value"], [round(p, 3) for p in d["p"]][:12])
