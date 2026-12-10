"""Evaluate the explanation pipeline on held-out test observations.

One reproducible draw of 50 unique test rows (seed EVAL_SEED). The first 30 are the
primary evaluation (assignment section 3); all 50 are the expanded analysis (section 5).
The 30 are included in the 50. Uses src.explain.CreditExplainer -- the same code as the app.
Explainer settings are fixed in src/config.py and were not changed after seeing these results.
Run: python scripts/03_evaluate_explanations.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (EVAL_SEED, FEATURES, FIGURES, LIME_SEED, N_EVAL_PRIMARY, N_EVAL_TOTAL,
                        RESULTS, STABILITY_SEEDS, TARGET, pretty_name)
from src.data import clean, load_raw
from src.explain import CreditExplainer, rank_features

OUT = RESULTS / "explanations"
OUT.mkdir(parents=True, exist_ok=True)

df, _ = clean(load_raw())
test_ids = pd.read_csv(RESULTS / "experiments" / "test_row_ids.csv")["row"].to_numpy()
rng = np.random.default_rng(EVAL_SEED)
sample_ids = rng.choice(test_ids, size=N_EVAL_TOTAL, replace=False)
ex = CreditExplainer()

records, details = [], []
for k, rid in enumerate(sample_ids):
    x = df.loc[[rid], FEATURES]
    t = time.time()
    r = ex.explain(x, seed=LIME_SEED)
    secs = time.time() - t
    ag = r["agreement"]
    records.append({
        "order": k + 1, "row_id": int(rid), "primary_30": k < N_EVAL_PRIMARY, "y_true": int(df.loc[rid, TARGET]),
        "p_default": r["p_default"], "pred_label": r["label"],
        "lime_r2": r["lime"]["r2"], "lime_model_pred": r["lime"]["model_pred"],
        "lime_surrogate_pred": r["lime"]["surrogate_pred"],
        "lime_surrogate_check_diff": abs(r["lime"]["surrogate_pred"] - r["lime"]["surrogate_pred_check"]),
        "lime_abs_gap_at_x": abs(r["lime"]["surrogate_pred"] - r["lime"]["model_pred"]),
        "shap_expected_value": r["shap"]["expected_value"], "shap_reconstructed": r["shap"]["reconstructed"],
        "shap_model_pred": r["shap"]["model_pred"], "shap_abs_error": r["shap"]["abs_error"],
        "top3_lime": "|".join(ag["top_lime"]), "top3_shap": "|".join(ag["top_shap"]),
        "shared": "|".join(ag["shared"]), "top3_agreement": ag["topk_agreement"],
        "n_comparable": ag["n_comparable"], "directional_agreement": ag["directional_agreement"],
        "seconds": secs,
    })
    details.append({"row_id": int(rid), "x": {f: int(x.iloc[0][f]) for f in FEATURES},
                    "lime_weights": r["lime"]["weights"], "shap_values": r["shap"]["values"],
                    "agreement": ag})
    print(f"{k+1:2d} row {rid:5d} p={r['p_default']:.3f} R2={r['lime']['r2']:.3f} "
          f"shapErr={r['shap']['abs_error']:.1e} top3={ag['topk_agreement']:.2f} dir={ag['directional_agreement']}")

res = pd.DataFrame(records)
res.to_csv(OUT / "per_observation.csv", index=False)
(OUT / "per_observation_details.json").write_text(json.dumps(details, indent=1))


def summarise(d: pd.DataFrame) -> dict:
    out = {"n": len(d)}
    for c in ["lime_r2", "lime_abs_gap_at_x", "shap_abs_error", "top3_agreement", "directional_agreement", "seconds"]:
        s = d[c].astype(float)
        out[c] = {"mean": s.mean(), "median": s.median(), "std": s.std(), "min": s.min(), "max": s.max(),
                  "n_defined": int(s.notna().sum())}
    out["directional_undefined_count"] = int(d["directional_agreement"].isna().sum())
    out["top3_agreement_counts"] = {f"{v:.2f}": int(n) for v, n in d["top3_agreement"].value_counts().sort_index().items()}
    out["lime_r2_below_0.5"] = int((d["lime_r2"] < 0.5).sum())
    out["lime_r2_0.5_to_0.7"] = int(((d["lime_r2"] >= 0.5) & (d["lime_r2"] < 0.7)).sum())
    out["lime_r2_at_least_0.7"] = int((d["lime_r2"] >= 0.7).sum())
    out["max_lime_surrogate_check_diff"] = float(d["lime_surrogate_check_diff"].max())
    out["share_predicted_default"] = float(d["pred_label"].mean())
    out["share_actual_default"] = float(d["y_true"].mean())
    lime_counts = pd.Series("|".join(d["top3_lime"]).split("|")).value_counts().head(6).to_dict()
    shap_counts = pd.Series("|".join(d["top3_shap"]).split("|")).value_counts().head(6).to_dict()
    out["most_frequent_top3_lime"] = lime_counts
    out["most_frequent_top3_shap"] = shap_counts
    return out


summary = {"primary_30": summarise(res[res.primary_30]), "all_50": summarise(res),
           "eval_seed": EVAL_SEED, "lime_seed": LIME_SEED,
           "note": "The 30 primary observations are the first 30 of the 50 (included in the 50)."}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))

# ---------------------------------------------------------------- representative cases (primary 30)
# Rules fixed before looking at results:
#  case 1: highest LIME R^2 among rows with the highest observed top-3 agreement (directional = 1 preferred)
#  case 2: lowest LIME R^2
#  case 3: lowest top-3 agreement; ties -> lowest directional agreement (undefined counts lowest) -> lower R^2
p = res[res.primary_30].copy()
p["dir_fill"] = p["directional_agreement"].fillna(-1)
best_top = p["top3_agreement"].max()
c1_pool = p[(p.top3_agreement == best_top)]
c1_pool = c1_pool[c1_pool.dir_fill == c1_pool.dir_fill.max()]
case1 = c1_pool.sort_values("lime_r2", ascending=False).iloc[0]
case2 = p[p.row_id != case1.row_id].sort_values("lime_r2").iloc[0]
case3 = (p[~p.row_id.isin([case1.row_id, case2.row_id])]
         .sort_values(["top3_agreement", "dir_fill", "lime_r2"]).iloc[0])
cases = {}
det = {d["row_id"]: d for d in details}
for name, c in [("case1_high_fidelity_agreement", case1), ("case2_low_fidelity", case2),
                ("case3_disagreement", case3)]:
    d = det[int(c.row_id)]
    cases[name] = {**{k: (v.item() if hasattr(v, "item") else v) for k, v in c.drop("dir_fill").items()},
                   "x": d["x"], "lime_weights": d["lime_weights"], "shap_values": d["shap_values"]}
(OUT / "cases.json").write_text(json.dumps(cases, indent=2, default=float))

fig, axes = plt.subplots(3, 2, figsize=(12, 11))
for row, (name, c) in enumerate(cases.items()):
    for col, (key, title) in enumerate([("lime_weights", "LIME weight (per 1 SD / category)"),
                                        ("shap_values", "SHAP value (probability points)")]):
        vals = c[key]
        top = rank_features(vals, 8)[::-1]
        v = [vals[f] for f in top]
        ax = axes[row, col]
        ax.barh([pretty_name(f) for f in top], v, color=["#E45756" if a > 0 else "#4C78A8" for a in v],
                hatch=None)
        for i, a in enumerate(v):
            ax.text(a, i, (" +" if a > 0 else " −") + f"{abs(a):.3f}", va="center",
                    ha="left" if a > 0 else "right", fontsize=7)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{name.split('_',1)[0]} row {c['row_id']}: {title}\nR²={c['lime_r2']:.2f}, "
                     f"top-3 agr={c['top3_agreement']:.2f}, p={c['p_default']:.2f}", fontsize=9)
        ax.tick_params(labelsize=7)
        lim = max(abs(np.array(v))) * 1.35; ax.set_xlim(-lim, lim)
fig.tight_layout(); fig.savefig(FIGURES / "explanation_cases.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- seed stability (pre-specified: first sampled row)
rid = int(sample_ids[0]); x = df.loc[[rid], FEATURES]
runs = []
for s in STABILITY_SEEDS:
    r = ex.lime(x, seed=s)
    top = rank_features(r["weights"], 3)
    runs.append({"seed": s, "r2": r["r2"], "surrogate_pred": r["surrogate_pred"], "model_pred": r["model_pred"],
                 "top3": top, "top3_signs": ["+" if r["weights"][f] > 0 else "-" for f in top],
                 "weights": r["weights"],
                 "ranks": {f: rank_features(r["weights"], len(FEATURES)).index(f) + 1 for f in FEATURES}})
appear = pd.Series([f for r in runs for f in r["top3"]]).value_counts()
stab_feats = list(appear.index)
coef_stats = {}
for f in stab_feats:
    w = np.array([r["weights"][f] for r in runs])
    coef_stats[f] = {"times_in_top3": int(appear[f]), "mean": float(w.mean()), "sd": float(w.std(ddof=1)),
                     "cv_abs": float(w.std(ddof=1) / abs(w.mean())) if w.mean() != 0 else None,
                     "sign_changes": bool((w > 0).any() and (w < 0).any()),
                     "ranks": [r["ranks"][f] for r in runs]}
distinct_sets = len({tuple(sorted(r["top3"])) for r in runs})
distinct_orders = len({tuple(r["top3"]) for r in runs})
stability = {"row_id": rid, "x": {f: int(x.iloc[0][f]) for f in FEATURES}, "seeds": STABILITY_SEEDS,
             "runs": [{k: v for k, v in r.items() if k not in ("weights", "ranks")} for r in runs],
             "feature_stats": coef_stats, "distinct_top3_sets": distinct_sets,
             "distinct_top3_orderings": distinct_orders,
             "shap_top3_same_row": rank_features(ex.shap(x)["values"], 3)}
(OUT / "seed_stability.json").write_text(json.dumps(stability, indent=2, default=float))
print(json.dumps({k: stability[k] for k in ["row_id", "distinct_top3_sets", "distinct_top3_orderings", "runs"]}, indent=1, default=float))

fig, ax = plt.subplots(figsize=(8, 3.8))
feats = stab_feats[:6]
for j, f in enumerate(feats):
    w = [r["weights"][f] for r in runs]
    ax.scatter([j] * len(w), w, color="#4C78A8", zorder=3)
    ax.errorbar(j + 0.15, np.mean(w), yerr=np.std(w, ddof=1), fmt="D", color="#E45756", capsize=4)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(range(len(feats))); ax.set_xticklabels([pretty_name(f) for f in feats], rotation=20, fontsize=8)
ax.set_ylabel("LIME weight"); ax.set_title(f"LIME weights over 5 seeds, test row {rid} (dots = runs, red = mean ± SD)")
fig.tight_layout(); fig.savefig(FIGURES / "lime_seed_stability.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- global SHAP (local -> global, Ch. 20 2.4)
gl_ids = np.random.default_rng(EVAL_SEED + 1).choice(test_ids, size=500, replace=False)
Xg = df.loc[gl_ids, FEATURES]
enc = ex.prep.transform(Xg)
sv = np.asarray(ex.shap_explainer.shap_values(enc))
if sv.ndim == 3:
    sv = sv[..., 1]
agg = pd.DataFrame(0.0, index=range(len(Xg)), columns=FEATURES)
for j, name in enumerate(ex.encoded_names):
    agg[ex.encoded_to_original[name]] += sv[:, j]
imp = agg.abs().mean().sort_values(ascending=False)
imp.to_csv(OUT / "global_mean_abs_shap.csv", header=["mean_abs_shap"])
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.4]})
top = imp.index[:12][::-1]
axes[0].barh([pretty_name(f) for f in top], imp[top].values, color="#4C78A8")
axes[0].set_xlabel("mean |SHAP| (probability points)"); axes[0].set_title("Global importance, 500 test rows")
for i, f in enumerate(top):
    v = Xg[f].rank(pct=True).values
    axes[1].scatter(agg[f].values, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.3, 0.3, len(v)),
                    c=v, cmap="coolwarm", s=6, alpha=0.7)
axes[1].set_yticks(range(len(top))); axes[1].set_yticklabels([pretty_name(f) for f in top], fontsize=8)
axes[1].axvline(0, color="black", lw=0.8); axes[1].set_xlabel("SHAP value (probability of default)")
axes[1].set_title("Beeswarm: red = high feature value, blue = low")
fig.tight_layout(); fig.savefig(FIGURES / "global_shap.png", dpi=150); plt.close(fig)
print("global top features:", imp.head(6).round(4).to_dict())
