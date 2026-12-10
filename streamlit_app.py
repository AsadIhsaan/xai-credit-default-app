"""Explainable credit-default predictor (Streamlit).

Loads saved artifacts only -- the model is never retrained here.
Run locally:  streamlit run streamlit_app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (ARTIFACTS, EDUCATION_LABELS, FEATURES, MARRIAGE_LABELS, MONTHS,
                        PAY_STATUS_LABELS, RESULTS, THRESHOLD, pretty_name)
from src.explain import CreditExplainer, rank_features
from src.narrative import R2_GOOD, plain_language
from src.validation import validate

st.set_page_config(page_title="Credit Default Risk, Explained", page_icon="💳", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1200px;}
  h1 {font-weight: 800; letter-spacing: -0.02em;}
  .hero {background: linear-gradient(135deg,#0f2b46 0%,#1d4e74 100%); color:#fff; padding:1.3rem 1.5rem;
         border-radius:14px; margin-bottom:1rem;}
  .hero h1 {color:#fff; margin:0 0 .3rem 0; font-size:1.9rem;}
  .hero p {margin:0; opacity:.92; font-size:1.02rem;}
  .step {display:inline-block; background:rgba(255,255,255,.14); border-radius:20px; padding:.15rem .7rem;
         margin:.5rem .4rem 0 0; font-size:.88rem;}
  .card {border-radius:14px; padding:1.1rem 1.3rem; border:2px solid; margin-bottom:.6rem;}
  .card.high {border-color:#b42318; background:#fef3f2;}
  .card.low  {border-color:#067647; background:#ecfdf3;}
  .card .big {font-size:2.6rem; font-weight:800; line-height:1.1; color:#101828;}
  .card .lab {font-size:1.15rem; font-weight:700; color:#101828;}
  .card .sub {color:#344054; font-size:.95rem;}
  .fielderr {color:#b42318; font-size:.82rem; margin-top:-.6rem; margin-bottom:.4rem; font-weight:600;}
  .pill {display:inline-block; padding:.1rem .55rem; border-radius:10px; background:#eef2f6; margin:.1rem;
         font-size:.85rem; color:#101828;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading saved model and explainers…")
def load_explainer():
    return CreditExplainer()


@st.cache_data
def load_json(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


try:
    EX = load_explainer()
except Exception as e:  # missing artifacts etc.
    st.error(f"Could not load the saved model artifacts: {e}. Run `python scripts/02_train.py` first.")
    st.stop()

SCHEMA = EX.schema
EXAMPLES = load_json(str(ARTIFACTS / "examples.json")) or {}
METRICS = load_json(str(RESULTS / "experiments" / "test_metrics.json"))
SELECTION = load_json(str(RESULTS / "experiments" / "model_selection.json"))
TYPICAL = {f: int(round(SCHEMA["train_median"][f])) for f in FEATURES}

# ------------------------------------------------------------------ state
if "inputs_initialised" not in st.session_state:
    for f, v in (EXAMPLES.get("Borderline") or TYPICAL).items():
        st.session_state[f"in_{f}"] = v
    st.session_state.inputs_initialised = True
    st.session_state.errors, st.session_state.warnings = {}, {}
    st.session_state.result, st.session_state.pending = None, None


def load_profile(values: dict):
    for f, v in values.items():
        st.session_state[f"in_{f}"] = v
    st.session_state.errors, st.session_state.warnings = {}, {}
    st.session_state.result = None


def on_submit():
    values = {f: st.session_state.get(f"in_{f}") for f in FEATURES}
    x, errors, warnings = validate(values, SCHEMA)
    st.session_state.errors, st.session_state.warnings = errors, warnings
    st.session_state.pending = x if not errors else None
    if errors:
        st.session_state.result = None


def display_value(f, v):
    if f == "EDUCATION":
        return EDUCATION_LABELS.get(int(v), v)
    if f == "MARRIAGE":
        return MARRIAGE_LABELS.get(int(v), v)
    if f.startswith("PAY_") and not f.startswith("PAY_AMT"):
        return PAY_STATUS_LABELS.get(int(v), v)
    if f.startswith(("BILL_AMT", "PAY_AMT", "LIMIT_BAL")):
        return f"NT${int(v):,}"
    return f"{int(v)}"


def field_error(f):
    msg = st.session_state.errors.get(f)
    if msg:
        st.markdown(f"<div class='fielderr'>⚠ {msg}</div>", unsafe_allow_html=True)


def money(f, label, help_=None):
    st.number_input(label, key=f"in_{f}", step=1000, format="%d", help=help_)
    field_error(f)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.subheader("About this model")
    if SELECTION:
        st.write(f"**Model:** {SELECTION['selected'].replace('_', ' ').title()} (tuned with 5-fold CV)")
    if METRICS and SELECTION:
        m = METRICS[SELECTION["selected"]]
        b = METRICS["logistic_regression"]
        st.write(f"**Held-out test ROC-AUC:** {m['roc_auc']:.3f} (logistic baseline {b['roc_auc']:.3f})")
        st.write(f"**Recall at {THRESHOLD:.0%} cut-off:** {m['recall']:.1%} · **Precision:** {m['precision']:.1%}")
    st.write("**Data:** UCI *Default of Credit Card Clients*, Taiwan, Apr–Sep 2005 (CC BY 4.0). "
             "Amounts are in New Taiwan dollars (NT$).")
    st.divider()
    st.subheader("Explanation settings")
    lime_seed = st.number_input("LIME random seed", min_value=0, max_value=10_000, value=0, step=1,
                                help="LIME uses random sampling. Change the seed and re-run to see how stable "
                                     "the LIME explanation is. SHAP (TreeSHAP) is deterministic.")
    st.caption("Explained output for both methods: predicted probability of **default** (class 1), probability scale.")

# ------------------------------------------------------------------ header
st.markdown("""
<div class="hero">
  <h1>💳 Credit Default Risk, Explained</h1>
  <p>Enter one credit-card customer's details. The model estimates the chance they miss next month's payment,
  and two independent methods (LIME and SHAP) show <b>which details drove that estimate</b>.</p>
  <span class="step">① Fill in or load an example</span><span class="step">② Predict</span>
  <span class="step">③ Read the explanation</span>
</div>""", unsafe_allow_html=True)

st.write("**Try an example profile** (real customers from the training data):")
cols = st.columns(len(EXAMPLES) + 1)
for c, (name, vals) in zip(cols, EXAMPLES.items()):
    c.button(name, use_container_width=True, on_click=load_profile, args=(vals,))
cols[-1].button("Typical values", use_container_width=True, on_click=load_profile, args=(TYPICAL,),
                help="Median of each field in the training data")

# ------------------------------------------------------------------ form
with st.form("customer"):
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("##### 👤 Customer profile")
            money("LIMIT_BAL", "Credit limit (NT$)", "Total credit granted to the customer and family")
            st.number_input("Age (years)", key="in_AGE", step=1, format="%d")
            field_error("AGE")
            st.selectbox("Education", options=list(EDUCATION_LABELS), key="in_EDUCATION",
                         format_func=lambda v: EDUCATION_LABELS[v])
            st.selectbox("Marital status", options=list(MARRIAGE_LABELS), key="in_MARRIAGE",
                         format_func=lambda v: MARRIAGE_LABELS[v])
    with c2:
        with st.container(border=True):
            st.markdown("##### 📅 Repayment status per month (2005)")
            st.caption("How the customer handled each month's bill. 'Revolving' = paid at least the minimum.")
            mc = st.columns(3)
            for i in range(1, 7):
                with mc[(i - 1) % 3]:
                    st.selectbox(MONTHS[i - 1], options=list(PAY_STATUS_LABELS), key=f"in_PAY_{i}",
                                 format_func=lambda v: PAY_STATUS_LABELS[v])
    c3, c4 = st.columns(2, gap="large")
    with c3:
        with st.container(border=True):
            st.markdown("##### 🧾 Bill statement amount (NT$)")
            st.caption("Negative = the customer has a credit balance.")
            bc = st.columns(2)
            for i in range(1, 7):
                with bc[(i - 1) % 2]:
                    money(f"BILL_AMT{i}", f"{MONTHS[i-1]} bill")
    with c4:
        with st.container(border=True):
            st.markdown("##### 💵 Amount paid (NT$)")
            st.caption("Payment made in that month (towards the previous bill).")
            pc = st.columns(2)
            for i in range(1, 7):
                with pc[(i - 1) % 2]:
                    money(f"PAY_AMT{i}", f"Paid in {MONTHS[i-1]}")
    st.form_submit_button("🔍  Predict and explain", type="primary", use_container_width=True, on_click=on_submit)

if st.session_state.errors:
    st.error("Please fix the highlighted fields: " + " ".join(st.session_state.errors.values()))
for msg in st.session_state.warnings.values():
    st.warning(msg)

# ------------------------------------------------------------------ compute (never retrains)
if st.session_state.pending is not None:
    x = st.session_state.pending
    try:
        with st.spinner("Running the model, LIME (5,000 perturbed samples) and SHAP…"):
            res = EX.explain(x, seed=int(lime_seed))
        st.session_state.result = {"res": res, "x": x.iloc[0].to_dict(), "seed": int(lime_seed)}
        st.toast(f"Result ready: {res['p_default']:.0%} chance of default. Scroll down ↓", icon="✅")
    except Exception as e:
        st.session_state.result = None
        st.error(f"Sorry, the explanation could not be calculated ({type(e).__name__}: {e}). "
                 "Please check the inputs and try again.")
    st.session_state.pending = None

out = st.session_state.result
if out is None:
    st.info("Fill in the form (or load an example) and press **Predict and explain**.")
    st.stop()

res, xrow = out["res"], out["x"]
disp = {f: display_value(f, xrow[f]) for f in FEATURES}
lime_r, shap_r, ag = res["lime"], res["shap"], res["agreement"]

# 1 ---------------------------------------------------------------- prediction
st.markdown("## Result")
k1, k2 = st.columns([1, 1.3], gap="large")
with k1:
    high = res["label"] == 1
    st.markdown(f"""
    <div class="card {'high' if high else 'low'}">
      <div class="lab">{'▲ Likely to DEFAULT' if high else '✔ Not likely to default'}</div>
      <div class="big">{res['p_default']:.1%}</div>
      <div class="sub">predicted probability of default next month</div>
      <div class="sub" style="margin-top:.4rem">P(default) = <b>{res['p_default']:.3f}</b> &nbsp;·&nbsp;
      P(no default) = <b>{res['p_no_default']:.3f}</b> &nbsp;·&nbsp; cut-off {THRESHOLD:.2f}</div>
    </div>""", unsafe_allow_html=True)
with k2:
    g = go.Figure(go.Indicator(
        mode="gauge+number", value=res["p_default"] * 100, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": "Risk of default"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#101828", "thickness": 0.3},
               "steps": [{"range": [0, THRESHOLD * 100], "color": "#d1fadf"},
                         {"range": [THRESHOLD * 100, 100], "color": "#fecdca"}],
               "threshold": {"line": {"color": "#b42318", "width": 3}, "value": THRESHOLD * 100}}))
    g.update_layout(height=210, margin=dict(l=20, r=20, t=40, b=0))
    st.plotly_chart(g, use_container_width=True)

# 2 ---------------------------------------------------------------- plain language
txt = plain_language(res, xrow, disp)
with st.container(border=True):
    st.markdown("#### 🗣️ In plain language")
    st.markdown(txt["headline"])
    for b in txt["bullets"]:
        st.markdown(f"- {b}")
    for c in txt["caution"]:
        st.caption("⚠️ " + c)

# 3 ---------------------------------------------------------------- charts
st.markdown("#### 📊 What drove this prediction")
st.caption("Both charts explain the same number: the model's **probability of default**. "
           "Bars to the right (▲, striped) push the risk **up**; bars to the left (▼, solid) push it **down**.")


def bar_chart(values: dict, title: str, xlab: str, fmt: str, n=10):
    top = rank_features(values, n)[::-1]
    v = [values[f] for f in top]
    labels = [f"{pretty_name(f)} = {disp[f]}" for f in top]
    fig = go.Figure(go.Bar(
        x=v, y=labels, orientation="h",
        marker=dict(color=["#d92d20" if a > 0 else "#1570ef" for a in v],
                    pattern=dict(shape=["/" if a > 0 else "" for a in v], fgcolor="white")),
        text=[("▲ +" if a > 0 else "▼ −") + format(abs(a), fmt) for a in v], textposition="outside",
        hovertemplate="%{y}<br>contribution: %{x:" + fmt + "}<extra></extra>"))
    lim = max(abs(a) for a in v) * 1.7 or 1
    fig.update_traces(cliponaxis=False)
    fig.update_layout(title=title, height=440, margin=dict(l=10, r=50, t=50, b=40),
                      xaxis=dict(title=xlab, range=[-lim, lim], zeroline=True, zerolinewidth=2,
                                 zerolinecolor="#101828"),
                      yaxis=dict(tickfont=dict(size=11)), font=dict(size=12))
    return fig


def shap_waterfall(values: dict, base: float, pred: float, n=8):
    top = rank_features(values, n)
    rest = sum(values[f] for f in FEATURES if f not in top)
    names = ["Average customer"] + [f"{pretty_name(f)} = {disp[f]}" for f in top] + \
            [f"{len(FEATURES)-n} other features", "This customer"]
    meas = ["absolute"] + ["relative"] * (n + 1) + ["total"]
    vals = [base] + [values[f] for f in top] + [rest, pred]
    txt_ = [f"{base:.3f}"] + [("▲ +" if a > 0 else "▼ −") + f"{abs(a):.3f}" for a in vals[1:-1]] + [f"{pred:.3f}"]
    fig = go.Figure(go.Waterfall(orientation="h", measure=meas, y=names, x=vals, text=txt_,
                                 textposition="outside",
                                 increasing=dict(marker=dict(color="#d92d20")),
                                 decreasing=dict(marker=dict(color="#1570ef")),
                                 totals=dict(marker=dict(color="#101828"))))
    cum, run = [], 0.0
    for m_, v_ in zip(meas, vals):
        run = v_ if m_ != "relative" else run + v_
        cum.append(run)
    hi = min(1.0, max(cum) * 1.3 + 0.05)
    fig.update_traces(cliponaxis=False)
    fig.update_layout(title="SHAP: from average risk to this customer's risk", height=440,
                      margin=dict(l=10, r=50, t=50, b=40), yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
                      xaxis=dict(title="probability of default", tickformat=".0%", range=[0, hi]))
    return fig


tab_s, tab_l = st.columns(2, gap="large")
with tab_s:
    view = st.radio("SHAP view", ["Waterfall", "Bars"], horizontal=True, label_visibility="collapsed")
    if view == "Waterfall":
        st.plotly_chart(shap_waterfall(shap_r["values"], shap_r["expected_value"], shap_r["reconstructed"]),
                        use_container_width=True)
    else:
        st.plotly_chart(bar_chart(shap_r["values"], "SHAP contributions (top 10)",
                                  "change in probability vs. average customer", ".3f"), use_container_width=True)
    st.caption("**SHAP** splits the gap between the average customer's risk and this customer's risk "
               "into one share per feature. The shares add up exactly.")
with tab_l:
    st.write("")
    st.write("")
    st.plotly_chart(bar_chart(lime_r["weights"], "LIME local weights (top 10)",
                              "slope: change in P(default) per 1 SD", ".3f"),
                    use_container_width=True)
    st.caption("**LIME** fits a simple straight-line model to thousands of slightly changed versions of this "
               "customer. Each bar is that model's slope: what happens to the risk if this feature goes **up** "
               "(numbers) or stays in **this category** (education, marital status).")
    if lime_r["r2"] < R2_GOOD:
        st.warning(f"LIME fit R² = {lime_r['r2']:.2f} is below 0.7, so the LIME bars are only a rough guide here.")

# 4 ---------------------------------------------------------------- agreement
st.markdown("#### 🤝 Do LIME and SHAP agree?")
a1, a2, a3 = st.columns(3)
a1.metric("Top-3 feature agreement", f"{len(ag['shared'])}/3 = {ag['topk_agreement']:.2f}")
a1.caption("features in both top-3 lists ÷ 3")
da = ag["directional_agreement"]
a2.metric("Same direction (shared features)",
          "n/a" if da is None else f"{len(ag['direction_matches'])}/{ag['n_comparable']} = {da:.2f}")
a2.caption("undefined when no feature is shared" if da is None else "shared features whose signs match")
a3.metric("LIME local fit R²", f"{lime_r['r2']:.2f}")
a3.caption("✔ good (≥ 0.7)" if lime_r["r2"] >= R2_GOOD else "⚠ caution: below the 0.7 guideline")
rows = []
for f in dict.fromkeys(ag["top_lime"] + ag["top_shap"]):
    lw, sv = lime_r["weights"][f], shap_r["values"][f]
    rows.append({"Feature": pretty_name(f), "Value": disp[f],
                 "LIME rank": rank_features(lime_r["weights"], 22).index(f) + 1,
                 "SHAP rank": rank_features(shap_r["values"], 22).index(f) + 1,
                 "LIME direction": "▲ raises" if lw > 0 else "▼ lowers",
                 "SHAP direction": "▲ raises" if sv > 0 else "▼ lowers",
                 "In both top-3": "✔ yes" if f in ag["shared"] else "✘ no",
                 "Same direction": ("✔" if (lw > 0) == (sv > 0) else "✘") if f in ag["shared"] else "–"})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
st.caption("Agreement = features in both top-3 lists ÷ 3 (ranked by absolute size). LIME and SHAP answer different "
           "questions (LIME: local slope; SHAP: contribution relative to the average customer), so a matching "
           "direction is a descriptive comparison, not proof that either is right.")

# 5 ---------------------------------------------------------------- diagnostics
with st.expander("🔬 Diagnostics (exact values)"):
    d1, d2 = st.columns(2, gap="large")
    with d1:
        st.markdown("**LIME**")
        st.table(pd.DataFrame({"value": [
            f"{lime_r['r2']:.4f}", f"{lime_r['model_pred']:.4f}", f"{lime_r['surrogate_pred']:.4f}",
            f"{abs(lime_r['surrogate_pred']-lime_r['model_pred']):.4f}", f"{lime_r['intercept']:.4f}",
            f"{lime_r['num_samples']:,}", f"{lime_r['kernel_width']:.3f}", str(out['seed'])]},
            index=["Local weighted fidelity R²", "Black-box P(default) at x", "Local surrogate prediction at x",
                   "|surrogate − black box| at x", "Surrogate intercept", "Perturbed samples",
                   "Kernel width (std. units)", "Random seed"]))
    with d2:
        st.markdown("**SHAP** (TreeSHAP, interventional, 100 training rows as background)")
        st.table(pd.DataFrame({"value": [
            f"{shap_r['expected_value']:.6f}", f"{sum(shap_r['values'].values()):+.6f}",
            f"{shap_r['reconstructed']:.6f}", f"{shap_r['model_pred']:.6f}", f"{shap_r['abs_error']:.2e}",
            shap_r["scale"]]},
            index=["Baseline (expected value)", "Sum of SHAP values", "Reconstructed output",
                   "Black-box P(default)", "|Reconstruction error|", "Output scale"]))
    full = pd.DataFrame({"Feature": [pretty_name(f) for f in FEATURES], "Code": FEATURES,
                         "Value": [disp[f] for f in FEATURES],
                         "LIME weight": [round(lime_r["weights"][f], 5) for f in FEATURES],
                         "SHAP value": [round(shap_r["values"][f], 5) for f in FEATURES]})
    st.dataframe(full, hide_index=True, use_container_width=True)
    st.download_button("Download this explanation (JSON)", json.dumps({"input": xrow, **res}, indent=2, default=float),
                       file_name="explanation.json", mime="application/json")

with st.expander("ℹ️ How to read this, and its limits"):
    st.markdown("""
- **What the model does:** it learned patterns from 30,000 Taiwanese credit-card customers in 2005. The percentage is
  the model's estimate, not a certainty. Around 1 in 5 customers in the data defaulted.
- **SHAP** compares this customer with an *average* customer and splits the difference fairly among the features
  (Shapley values from game theory). The pieces always add up to the prediction.
- **LIME** looks only at customers *very similar* to this one and fits a straight line. Its **R²** tells you how well
  that straight line copies the real model nearby. Below 0.7, trust it less. LIME is random, so a different seed can
  give slightly different bars.
- **Limits:** explanations describe the model, not the real world. A bar does not mean that changing that value
  would change what really happens. Correlated features (for example the six monthly bills) can share or swap credit.
  Values outside the range seen in training make the prediction less reliable. This is a course project, not a lending tool.
""")
