"""End-to-end checks. Run: pytest -q   (needs the artifacts from scripts/02_train.py)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS, FEATURES  # noqa: E402
from src.explain import CreditExplainer, agreement  # noqa: E402
from src.validation import validate  # noqa: E402

EXAMPLES = json.loads((ARTIFACTS / "examples.json").read_text())


@pytest.fixture(scope="module")
def ex():
    return CreditExplainer()


def test_positive_class_mapping(ex):
    assert list(ex.model.classes_) == [0, 1]
    x = pd.DataFrame([EXAMPLES["High risk"]])[FEATURES]
    p = ex.predict_proba(x)[0]
    assert abs(p.sum() - 1) < 1e-9
    r = ex.explain(x)
    assert r["p_default"] == pytest.approx(p[1])
    assert r["lime"]["model_pred"] == pytest.approx(p[1])      # LIME explains class 1
    assert r["shap"]["model_pred"] == pytest.approx(p[1])      # SHAP explains class 1


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_shap_reconstruction_and_lime_surrogate(ex, name):
    x = pd.DataFrame([EXAMPLES[name]])[FEATURES]
    r = ex.explain(x)
    s = r["shap"]
    assert s["reconstructed"] == pytest.approx(s["expected_value"] + sum(s["values"].values()))
    assert s["abs_error"] < 1e-5
    assert set(s["values"]) == set(FEATURES) and set(r["lime"]["weights"]) == set(FEATURES)
    assert r["lime"]["surrogate_pred"] == pytest.approx(r["lime"]["surrogate_pred_check"], abs=1e-9)
    assert 0 <= r["agreement"]["topk_agreement"] <= 1


def test_negative_prediction_still_explains_default_probability(ex):
    x = pd.DataFrame([EXAMPLES["Low risk"]])[FEATURES]
    r = ex.explain(x)
    assert r["label"] == 0 and r["p_default"] < 0.5
    assert r["shap"]["reconstructed"] == pytest.approx(r["p_default"], abs=1e-5)


def test_lime_reproducible_with_seed(ex):
    x = pd.DataFrame([EXAMPLES["Borderline"]])[FEATURES]
    a, b = ex.lime(x, seed=3), ex.lime(x, seed=3)
    # RF averages trees in parallel threads, so sums can differ at ~1e-18; compare with a tolerance
    assert all(abs(a["weights"][f] - b["weights"][f]) < 1e-12 for f in FEATURES)
    c = ex.lime(x, seed=4)
    assert any(abs(a["weights"][f] - c["weights"][f]) > 1e-9 for f in FEATURES)  # a different seed differs


def test_agreement_rules():
    f = FEATURES
    lime_w = {k: 0.0 for k in f}; shap_v = {k: 0.0 for k in f}
    lime_w.update({f[0]: 0.5, f[1]: -0.4, f[2]: 0.3})
    shap_v.update({f[0]: 0.2, f[1]: 0.1, f[3]: 0.05})
    ag = agreement(lime_w, shap_v)
    assert ag["shared"] == [f[0], f[1]] and ag["topk_agreement"] == pytest.approx(2 / 3)
    assert ag["directional_agreement"] == pytest.approx(0.5)
    none = agreement({k: 0.0 for k in f} | {f[0]: 1.0}, {k: 0.0 for k in f} | {f[5]: 1.0, f[6]: 0.5, f[7]: 0.2})
    assert none["directional_agreement"] is None or none["n_comparable"] == 0


def test_validation():
    good = EXAMPLES["Borderline"]
    x, err, _ = validate(good)
    assert not err and list(x.columns) == FEATURES
    bad = dict(good, AGE=12, PAY_AMT1=-5, EDUCATION=9, LIMIT_BAL=None, BILL_AMT2="abc", PAY_1=2.5)
    x, err, _ = validate(bad)
    assert x is None
    assert set(err) == {"AGE", "PAY_AMT1", "EDUCATION", "LIMIT_BAL", "BILL_AMT2", "PAY_1"}


def test_extrapolation_warning():
    schema = json.loads((ARTIFACTS / "feature_schema.json").read_text())
    x, err, warn = validate(dict(EXAMPLES["Borderline"], LIMIT_BAL=5_000_000), schema)
    assert not err and "LIMIT_BAL" in warn


# ---------------------------------------------------------------- the Streamlit app itself
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)


def test_app_example_and_predict():
    at = _app().run()
    assert not at.exception
    at.button[2].click().run()                       # "High risk" example button
    assert at.session_state["in_PAY_1"] == EXAMPLES["High risk"]["PAY_1"]
    at.button[-1].click().run()                      # form submit
    assert not at.exception
    res = at.session_state["result"]["res"]
    assert res["shap"]["abs_error"] < 1e-5
    md = " ".join(m.value for m in at.markdown)
    assert "chance of default" in md


def test_app_invalid_input_keeps_entries():
    at = _app().run()
    at.number_input(key="in_AGE").set_value(5)
    at.number_input(key="in_PAY_AMT1").set_value(-100)
    at.button[-1].click().run()
    assert not at.exception
    assert at.session_state["result"] is None
    assert set(at.session_state["errors"]) == {"AGE", "PAY_AMT1"}
    assert at.session_state["in_AGE"] == 5               # entry preserved
    assert any("fix the highlighted" in e.value for e in at.error)
