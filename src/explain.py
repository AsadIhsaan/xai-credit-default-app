"""Shared LIME + SHAP explanation code.

Used by BOTH the Streamlit app and scripts/03_evaluate_explanations.py, so the
numbers in the report come from exactly the code users run.

Explained output (both methods): the model's predicted PROBABILITY OF DEFAULT
(positive class, label 1), on the probability scale, for every observation --
also when the predicted label is "no default".
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from .config import (ARTIFACTS, CATEGORICAL, FEATURES, LIME_NUM_SAMPLES, LIME_SEED,
                     THRESHOLD)

POS_CLASS = 1  # index of "default" in predict_proba
KERNEL_WIDTH = 0.75 * np.sqrt(len(FEATURES))  # LIME default for p features (standardised units)


class CreditExplainer:
    """Loads saved artifacts (never retrains) and explains single observations."""

    def __init__(self, artifacts_dir=ARTIFACTS):
        self.dir = artifacts_dir
        self.pipe = joblib.load(artifacts_dir / "model_pipeline.joblib")
        self.prep = self.pipe.named_steps["prep"]
        self.model = self.pipe.named_steps["model"]
        self.schema = json.loads((artifacts_dir / "feature_schema.json").read_text())
        self.config = json.loads((artifacts_dir / "explainer_config.json").read_text())
        bg = pd.read_csv(artifacts_dir / "background_train.csv")[FEATURES]
        self.bg_lime = bg.iloc[: self.config["background_size_lime"]]
        self.bg_shap = bg.iloc[: self.config["background_size_shap"]]
        assert list(self.model.classes_) == [0, 1], "positive class must be at index 1"

        # Encoded column -> original feature (one-hot columns are summed back)
        self.encoded_names = list(self.prep.get_feature_names_out())
        self.encoded_to_original = {}
        for name in self.encoded_names:
            orig = next((c for c in CATEGORICAL if name.startswith(c + "_")), name)
            self.encoded_to_original[name] = orig

        # SHAP: TreeSHAP, interventional, output = probability of class 1
        self.shap_explainer = shap.TreeExplainer(
            self.model,
            data=self.prep.transform(self.bg_shap),
            feature_perturbation="interventional",
            model_output="probability",
        )

    # ---------------------------------------------------------------- model
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(X[FEATURES])

    def _predict_fn(self, arr: np.ndarray) -> np.ndarray:
        return self.pipe.predict_proba(pd.DataFrame(arr, columns=FEATURES))

    # ---------------------------------------------------------------- LIME
    def _lime_explainer(self, seed: int) -> LimeTabularExplainer:
        # Built fresh on every call: LIME's internal RandomState advances with each
        # explanation, so re-using a cached explainer would make "seed 0" give a
        # different answer on the second click. A fresh one makes each seed reproducible.
        return LimeTabularExplainer(
                training_data=self.bg_lime.values.astype(float),
                feature_names=FEATURES,
                categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
                class_names=["No default", "Default"],
                mode="classification",
                discretize_continuous=False,     # continuous slopes, as in Ch. 19 (2.12-2.14)
                sample_around_instance=True,     # perturb around x (the "zone" of Ch. 19)
                kernel_width=KERNEL_WIDTH,       # = package default 0.75 * sqrt(p), stated explicitly
                random_state=seed,
            )

    def lime(self, x: pd.DataFrame, seed: int = LIME_SEED,
             num_samples: int = LIME_NUM_SAMPLES) -> dict:
        lx = self._lime_explainer(seed)
        row = x[FEATURES].iloc[0].values.astype(float)
        exp = lx.explain_instance(row, self._predict_fn, labels=(POS_CLASS,),
                                  num_features=len(FEATURES), num_samples=num_samples)
        weights = {FEATURES[i]: float(w) for i, w in exp.as_map()[POS_CLASS]}
        intercept = float(exp.intercept[POS_CLASS])
        local_pred = float(np.ravel(exp.local_pred)[0])

        # Independent check: surrogate evaluated at the observation itself.
        # LIME fits on standardised values; categorical features are 1 at x.
        scaled = (row - lx.scaler.mean_) / lx.scaler.scale_
        for c in CATEGORICAL:
            scaled[FEATURES.index(c)] = 1.0
        recomputed = intercept + sum(weights[f] * scaled[FEATURES.index(f)] for f in FEATURES)

        return {
            "weights": weights,                       # slope per 1 SD (numeric) / same-category effect
            "r2": float(exp.score),                    # local weighted fidelity R^2
            "model_pred": float(exp.predict_proba[POS_CLASS]),
            "surrogate_pred": local_pred,
            "surrogate_pred_check": float(recomputed),
            "intercept": intercept,
            "kernel_width": KERNEL_WIDTH,
            "seed": seed,
            "num_samples": num_samples,
        }

    # ---------------------------------------------------------------- SHAP
    def shap(self, x: pd.DataFrame) -> dict:
        enc = self.prep.transform(x[FEATURES])
        sv = np.asarray(self.shap_explainer.shap_values(enc))
        if sv.ndim == 3:            # (n, features, classes) in some versions
            sv = sv[..., POS_CLASS]
        sv = sv.reshape(-1)
        ev = np.asarray(self.shap_explainer.expected_value).reshape(-1)
        ev = float(ev[POS_CLASS] if ev.size == 2 else ev[0])

        by_original = {f: 0.0 for f in FEATURES}
        for name, v in zip(self.encoded_names, sv):
            by_original[self.encoded_to_original[name]] += float(v)

        model_pred = float(self.predict_proba(x)[0, POS_CLASS])
        recon = ev + float(sv.sum())
        return {
            "values": by_original,
            "expected_value": ev,
            "reconstructed": recon,
            "model_pred": model_pred,
            "abs_error": abs(recon - model_pred),
            "scale": "probability of default (class 1)",
        }

    # ---------------------------------------------------------------- both
    def explain(self, x: pd.DataFrame, seed: int = LIME_SEED) -> dict:
        proba = self.predict_proba(x)[0]
        lime_res = self.lime(x, seed=seed)
        shap_res = self.shap(x)
        return {
            "p_default": float(proba[POS_CLASS]),
            "p_no_default": float(proba[0]),
            "label": int(proba[POS_CLASS] >= THRESHOLD),
            "lime": lime_res,
            "shap": shap_res,
            "agreement": agreement(lime_res["weights"], shap_res["values"]),
        }


def rank_features(contrib: dict, k: int = 3) -> list:
    """Top-k features by |contribution|. Ties broken by the fixed schema order
    (stable sort), so the ranking is deterministic."""
    order = sorted(FEATURES, key=lambda f: (-abs(contrib.get(f, 0.0)), FEATURES.index(f)))
    return order[:k]


def agreement(lime_w: dict, shap_v: dict, k: int = 3, zero_tol: float = 1e-12) -> dict:
    """Top-k agreement = |top_k(LIME) ∩ top_k(SHAP)| / k.

    Directional agreement = share of the shared features whose signs match.
    A shared feature whose contribution is (numerically) zero in either method has
    no direction and is skipped; if no shared feature has a direction in both,
    directional agreement is undefined (None).
    """
    top_l, top_s = rank_features(lime_w, k), rank_features(shap_v, k)
    shared = [f for f in top_l if f in top_s]
    comparable = [f for f in shared if abs(lime_w[f]) > zero_tol and abs(shap_v[f]) > zero_tol]
    matches = [f for f in comparable if np.sign(lime_w[f]) == np.sign(shap_v[f])]
    return {
        "top_lime": top_l,
        "top_shap": top_s,
        "shared": shared,
        "topk_agreement": len(shared) / k,
        "n_comparable": len(comparable),
        "direction_matches": matches,
        "directional_agreement": (len(matches) / len(comparable)) if comparable else None,
    }


@lru_cache(maxsize=1)
def get_explainer() -> CreditExplainer:
    return CreditExplainer()
