# Credit Default Risk, Explained: an explainable ML web app

Machine Learning, Project 2. A model predicts whether a credit-card customer will **default next month**. For every
prediction, the app shows explanations from **LIME** and **SHAP**, diagnostics for each, and how far the two agree.

- **Live app:** https://xai-credit-default.streamlit.app  ·  **Repository:** https://github.com/AsadIhsaan/xai-credit-default-app
- **Report:** [`reports/REPORT.md`](reports/REPORT.md) · **Viva guide:** [`reports/VIVA_GUIDE.md`](reports/VIVA_GUIDE.md) · **Scope map:** [`docs/scope_map.md`](docs/scope_map.md)

## Dataset

UCI *Default of Credit Card Clients* (Yeh & Lien, 2009), UCI id 350, licence **CC BY 4.0**.
30,000 customers from Taiwan (Apr–Sep 2005). The target is `default payment next month` (1 = default).

The raw data is **not** committed. To get it:

```bash
# download (about 5.5 MB) and put the zip, or the .xls inside it, in data/raw/
curl -L -o data/raw/default+of+credit+card+clients.zip \
  "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
# SHA-256 of the zip we used: 56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602
```

After cleaning: **29,965 rows** and **22 original input features**. Removed: `ID`, `SEX` (protected attribute, kept only
for an audit), and 35 exact duplicate rows. Full details are in the report.

## Repository structure

```
streamlit_app.py            the web app (loads artifacts, never trains)
src/
  config.py                 paths, seeds, feature schema, labels
  data.py                   load + clean the UCI file
  modeling.py               pipelines and hyperparameter grids
  explain.py                LIME + SHAP + agreement, shared by the app and the evaluation
  validation.py             field-level input validation
  narrative.py              plain-language summary
scripts/
  01_eda.py                 EDA figures and summary
  02_train.py               split, 5-fold CV tuning, selection, test metrics, save artifacts
  02b_supplementary_baseline.py  logistic regression with one-hot repayment codes (training CV only)
  03_evaluate_explanations.py   30/50 test-observation evaluation, cases, seed stability, global SHAP
  04_investigate_cases.py   post-hoc probes of the 3 cases (ICE curves, kernel width); changes nothing deployed
artifacts/                  model_pipeline.joblib, feature_schema.json, explainer_config.json,
                            background_train.csv (2,000 training rows), examples.json
results/
  experiments/              CV results per model, model selection, test metrics, audit, run info
  explanations/             per-observation results, summary, cases, seed stability
  figures/                  every figure used in the report
tests/test_pipeline.py      end-to-end checks (model, LIME, SHAP, validation, the app itself)
reports/                    REPORT.md, VIVA_GUIDE.md, screenshots/
docs/scope_map.md           technique → course chapter → assignment requirement
```

## Reproduce

Python 3.13 (3.11 or newer should work). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # app + experiments
pip install pytest                 # optional, for the tests

python scripts/01_eda.py                     # ~5 s
python scripts/02_train.py                   # ~15 min on 2 CPU cores; writes artifacts/ and results/experiments/
python scripts/02b_supplementary_baseline.py # ~10 s
python scripts/03_evaluate_explanations.py   # ~2 min; writes results/explanations/
python scripts/04_investigate_cases.py       # ~30 s
pytest -q                                    # 11 checks, including the app run headless
```

All randomness is seeded (`src/config.py`: split/CV/models 42, evaluation draw 2026, LIME seed 0, stability seeds 0–4).
Re-running `02_train.py` recreates the same artifacts with the same library versions.

## Run the app

```bash
streamlit run streamlit_app.py
```

At startup the app loads `artifacts/model_pipeline.joblib` and builds the SHAP TreeExplainer from the saved background
rows (`artifacts/background_train.csv`). It builds a LIME explainer for each request from the same saved rows.
**No model is trained at startup or on a request.**

## Deploy (Streamlit Community Cloud, free)

1. Push this repository to GitHub. The artifacts (≈ 9 MB) are committed; the raw data is not needed by the app.
2. Go to https://share.streamlit.io, choose **Create app → Deploy a public app from GitHub**, then pick the repo,
   branch `main` and file `streamlit_app.py`.
3. Under **Advanced settings**, choose Python **3.13** (the version used to create the artifacts).
4. Deploy. The first build installs `requirements.txt` (a few minutes).

## Explanation settings (fixed before evaluation)

| | LIME | SHAP |
|---|---|---|
| Explained output | P(default), class 1, probability scale | P(default), class 1, probability scale |
| Method | `LimeTabularExplainer`, continuous (no discretisation), samples drawn around *x*, Gaussian kernel width 0.75·√22 ≈ 3.52, 5,000 samples, Ridge surrogate | `TreeExplainer`, interventional, `model_output="probability"` |
| Background | 2,000 random training rows (feature statistics) | first 100 of those rows (shap would subsample a larger background to 100) |
| Mapping to original features | LIME works directly on the 22 original features | one-hot SHAP values summed per original feature |
