# Project 2: Building and Deploying an Explainable ML Application

**Course:** Machine Learning · **Due:** 11 December 2026, 11:55 PM
**Team:** _[Member 1 name, ID]_ · _[Member 2 name, ID]_ · _[Member 3 name, ID]_
**Live app:** https://xai-credit-default.streamlit.app · **GitHub:** https://github.com/AsadIhsaan/xai-credit-default-app

> Every number in this report comes from a file under `results/`, produced by the scripts in `scripts/`. File names are
> given in brackets so each figure can be checked.

---

## 1. Modelling workflow

### 1.1 Problem

The task is to predict whether a credit-card customer will **default on next month's payment** (binary
classification, 1 = default). A bank would use the probability to prioritise follow-up. The bank, a regulator and
the customer would all reasonably ask *why* a customer was flagged. That is why explanations matter here, the same
setting as the loan examples in Chapters 19 and 20.

### 1.2 Dataset choice

| Candidate | Rows | Useful inputs | Verdict |
|---|---|---|---|
| UCI Adult (income) | 48,842 | 14 | Fails the "more than 15 features" rule |
| UCI Bank Marketing | 45,211 | 16, but `duration` is only known after the call (leaks the outcome), leaving 15 | Fails after removing leakage |
| **UCI Default of Credit Card Clients** (id 350, Yeh & Lien 2009) | 30,000 | 23 raw, **22 used** | **Selected** |

The selected dataset has an official download source, documented feature definitions and a CC BY 4.0 licence.
All of its inputs are things a user can type into a form. We chose it on these criteria only; no test-set results
were looked at when choosing.

### 1.3 Data, cleaning and exclusions (`results/eda_summary.json`)

| Step | Result |
|---|---|
| Raw file | 30,000 rows, 25 columns (ID, 23 inputs, target) |
| Renamed | `PAY_0` → `PAY_1` (so months 1–6 line up), target → `default` |
| Undocumented category codes | EDUCATION 0/5/6 (345 rows) → 4 "Other"; MARRIAGE 0 (54 rows) → 3 "Other" |
| Missing values | 0 |
| Exact duplicate rows (all inputs + SEX + target) | 35, removed **before** splitting so a profile cannot be in both train and test |
| Excluded columns | `ID` (identifier); `SEX` (protected attribute; not a model input, kept only for the audit in §1.7) |
| **Retained** | **29,965 rows, 22 original input features**, 22.1 % positive (6,630 defaults) |

**The 22 features:** `LIMIT_BAL` (credit limit, NT$), `EDUCATION` (categorical, 4 levels), `MARRIAGE` (categorical,
3 levels), `AGE`, `PAY_1`–`PAY_6` (repayment status Sep→Apr 2005: −2 no credit used, −1 paid in full, 0 revolving
(minimum paid), k = k months late), `BILL_AMT1`–`BILL_AMT6` (bill statement amounts), `PAY_AMT1`–`PAY_AMT6`
(amounts paid). Each categorical variable counts as **one** feature, even though it becomes several one-hot columns.

**Leakage check.** Every input describes April–September 2005; the target is October. No column is recorded after
the outcome. `PAY_1` is strongly predictive but legitimate: it is known at prediction time.

### 1.4 EDA (`results/figures/eda_*.png`)

- **Class balance:** 77.9 % no default, 22.1 % default, a moderate imbalance. Accuracy alone is therefore
  misleading: predicting "no default" for everyone already scores 77.9 %.
- **Repayment status is a step, not a line** (`eda_pay1_default_rate.png`). The default rate is about 13–17 % for
  statuses −2, −1 and 0, 34 % at "1 month late", and jumps to about 69 % at "2 months late" and above. This shape
  matters for both the model choice and the explanations.
- **Strong correlations:** the six monthly bill amounts are highly correlated (every pair r ≥ 0.80,
  `eda_correlation.png`), and so are neighbouring repayment statuses. Ch. 19 §2.15 and Ch. 20 §2.6 warn that
  explanation methods can share or swap credit between correlated features.
- Money columns are heavily right-skewed. Some bills are negative (credit balances), which is valid.

![class balance](../results/figures/eda_class_balance.png) ![PAY_1](../results/figures/eda_pay1_default_rate.png)

### 1.5 Split, preprocessing and leakage controls

- **Split:** stratified 80/20, seed 42 → 23,972 training rows, 5,993 test rows (both 22.1 % positive).
  The data are independent customers at one time point, so a stratified random split is appropriate.
  The test-row IDs are saved (`results/experiments/test_row_ids.csv`).
- **Preprocessing inside a `Pipeline`:** a `ColumnTransformer` applies StandardScaler to the numeric columns
  (logistic regression only; trees need no scaling) and OneHotEncoder (`handle_unknown="ignore"`) to EDUCATION and
  MARRIAGE. Because the transformer is a pipeline step, `GridSearchCV` refits it on the training part of each fold.
  The test set is never seen by the scaler, the encoder, the tuner, the model selection or the threshold choice.
- **Decision threshold:** fixed at 0.5, as in the course. It was not tuned.

### 1.6 Model experiments (`results/experiments/`)

Five-fold stratified CV on the training set only, scored by ROC-AUC (threshold-free and suited to the imbalance).
PR-AUC, log loss, F1 and balanced accuracy were recorded too. All 38 configurations are in `cv_results_*.csv`.

| Model | Grid searched | Configs | Best setting | CV ROC-AUC (mean ± SD) | CV PR-AUC |
|---|---|---|---|---|---|
| Logistic regression (interpretable baseline) | C ∈ {0.01, 0.1, 1, 10} | 4 | C = 10 | 0.7242 ± 0.0109 | 0.503 |
| Random Forest, 300 trees | max_depth {6, 10, None} × min_samples_leaf {1, 5, 20} × max_features {sqrt, 0.5} | 18 | depth None, leaf 20, sqrt | **0.7865 ± 0.0077** | 0.561 |
| XGBoost | n_estimators {200, 400} × max_depth {3, 5} × learning_rate {0.03, 0.1} × subsample {0.8, 1.0} | 16 | 200, depth 5, lr 0.03, sub 0.8 | 0.7860 ± 0.0082 | 0.562 |

Logistic regression is almost flat in C (0.7229–0.7242), so the best C sitting at the edge of the grid does not matter.

**Selection rule, written in the code before any test evaluation** (`model_selection.json`): deploy the black-box
family with the highest mean CV ROC-AUC. **Random Forest** was selected. Its lead over XGBoost (0.0005) is far smaller
than the fold-to-fold SD (≈ 0.008), so the two are statistically indistinguishable. We kept the pre-stated rule rather
than switching after the fact. Random Forest's training AUC (0.89) is above its CV AUC, showing some overfitting, but
`min_samples_leaf = 20` keeps it in check, and the CV/test scores are what count.

### 1.7 Held-out test performance (`test_metrics.csv`, `test_roc_pr.png`, `test_confusion_matrices.png`)

Evaluated once, after selection. Threshold 0.5.

| Model | ROC-AUC | PR-AUC | Log loss | Brier | Accuracy | Bal. acc. | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.717 | 0.506 | 0.467 | 0.145 | 0.814 | 0.613 | 0.730 | 0.253 | 0.375 | 4543 | 124 | 991 | 335 |
| **Random Forest (deployed)** | **0.774** | **0.554** | **0.433** | **0.136** | 0.818 | 0.651 | 0.666 | 0.352 | 0.461 | 4433 | 234 | 859 | 467 |
| XGBoost | 0.774 | 0.557 | 0.432 | 0.135 | 0.818 | 0.655 | 0.661 | 0.364 | 0.469 | 4420 | 247 | 844 | 482 |

Majority-class accuracy is 0.779, so accuracy hardly separates the models; ROC-AUC, PR-AUC and recall do.
At the 0.5 cut-off the Random Forest catches **35 % of defaulters** (467 of 1,326), with two out of three flags
correct. A bank that cares more about missed defaulters would lower the threshold. The app shows the probability, so
the user is not limited to the 0.5 label.

![ROC/PR](../results/figures/test_roc_pr.png)
![confusion](../results/figures/test_confusion_matrices.png)

**Group-outcome audit by SEX** (SEX is not an input; Ch. 19 §2.2 warns that removing a column does not remove bias).
On the test set: recall 34 % for men vs 36 % for women, false-positive rate 5.8 % vs 4.5 %, ROC-AUC 0.750 vs 0.790
(`group_audit_sex.csv`). The gaps are small, but this is one check on one split, not a fairness certificate.
Age, education and marital status could act as proxies.

### 1.8 Accuracy vs interpretability: is the black box worth it?

- **Gain:** +0.062 CV ROC-AUC (0.786 vs 0.724) and +0.057 test ROC-AUC (0.774 vs 0.717). At 0.5, recall rises from
  25 % to 35 % (132 more defaulters caught out of 1,326) for 110 more false alarms. This gain is real and consistent
  across folds, but modest in absolute terms.
- **Why the gap exists:** the baseline treats repayment status as a straight line, but EDA shows a step at
  "2 months late" (§1.4). Trees capture the step automatically.
- **Supplementary check, in the spirit of Rudin (2019) (Ch. 19 §2.3):** a logistic regression with the six repayment
  codes one-hot encoded reaches **CV ROC-AUC 0.769 ± 0.009** (training CV only, test not used,
  `supplementary_logreg_onehot_pay.json`). A better-specified interpretable model closes about **70 % of the gap**,
  leaving roughly +0.017 for the Random Forest.
- **Our judgement:** for a real lending decision, the remaining ~0.02 AUC would probably *not* justify losing a model
  whose coefficients *are* the explanation, especially since §3 shows our post-hoc explanations are only partly
  reliable. We still deploy the Random Forest because the assignment requires a black box. The project is a useful
  demonstration of what post-hoc explanation can and cannot recover.

---

## 2. Explainability: implementation

### 2.1 One explained output for both methods

Both LIME and SHAP explain **`predict_proba[:, 1]`, the probability of default (class 1), on the probability scale**.
This holds for every observation, including those predicted "no default". `model.classes_ == [0, 1]` is asserted at
load time, and the tests check that LIME's and SHAP's "black-box prediction" equal `predict_proba[:, 1]`
(`tests/test_pipeline.py`). The same module, `src/explain.py`, is used by the app and the evaluation.

### 2.2 LIME (Ch. 19 §2.12–2.15)

`LimeTabularExplainer` on the **22 original features**, so no remapping is needed:
- `discretize_continuous=False`: continuous slopes, as in the by-hand example of Ch. 19 §2.14;
- `sample_around_instance=True`: perturbations are drawn around *x*, the "zone" of §2.12, with each feature's
  training SD;
- Gaussian kernel, width **0.75·√22 ≈ 3.52** (the package default, set explicitly), 5,000 samples, Ridge surrogate
  (the package default);
- EDUCATION and MARRIAGE are declared categorical. LIME samples them from training frequencies, and their weight means
  "being in this category vs another";
- training statistics come from 2,000 random training rows saved in `artifacts/background_train.csv`.

**Reported diagnostics:** the local weighted fidelity R² (`exp.score`), the black-box prediction at *x*, and the
**surrogate prediction at *x*** (`exp.local_pred`). We verified that `local_pred` is the surrogate evaluated at the
observation itself: recomputing *intercept + Σ wⱼ·zⱼ* from the standardised *x* matches it to ≤ 1.1 × 10⁻¹⁶ on all 50
observations. **The sign of a LIME weight is a local slope:** + means "if this value went up, the risk would go up".

*Issue found and fixed:* LIME's internal random generator advances on every call, so a cached explainer gave a
different answer for "seed 0" on the second click. The app now builds a fresh LIME explainer per request, so each
seed is exactly reproducible (tested).

### 2.3 SHAP (Ch. 20 §2.3–2.6)

`shap.TreeExplainer(model, data=background, feature_perturbation="interventional", model_output="probability")`,
with background = **100 random training rows**. *Issue found and fixed:* shap 0.54 silently subsamples a larger
background to 100 rows, so we use exactly 100 to keep the stated configuration true.

- **Mapping:** the model sees 27 encoded columns. SHAP values of the one-hot columns are **summed** back to EDUCATION
  and MARRIAGE. This is valid because SHAP values are additive (local accuracy, Ch. 20 §2.4).
- **Diagnostics:** baseline φ₀ = **0.183** (mean predicted P(default) over the background), the reconstructed output
  φ₀ + Σφⱼ, and |reconstruction − predict_proba[:, 1]|. Scale: probability.
- **The sign of a SHAP value is a contribution relative to the average customer**: + means "this value puts the
  customer above average risk".

### 2.4 Agreement (Ch. 20 §2.7)

Both methods are ranked by |value|. Ties are broken by the fixed feature order, so the ranking is deterministic.
**Top-3 agreement** = |top-3(LIME) ∩ top-3(SHAP)| / 3. **Directional agreement** = the share of the shared
top-3 features whose signs match. A feature with an exactly zero value in either method has no direction and is
skipped. If no shared feature is left, directional agreement is **undefined** (reported as n/a and counted).
Because LIME's sign is a slope and SHAP's is a contribution against the average customer, matching signs are a
**descriptive** comparison. The course's applicant A (Ch. 20 §2.7) shows that both can be right while disagreeing.

---

## 3. Evaluation of explanations (`results/explanations/`)

One reproducible draw of **50 unique test observations** (seed 2026). The **first 30 are the primary evaluation**
(assignment §3); **all 50 (which include those 30)** are the expanded analysis requested in §5. The explainer
settings were fixed in `src/config.py` before this run and were not changed afterwards. Each explanation took
0.32–0.45 s.

| Metric | Primary 30: mean | median | min–max | All 50: mean | median | min–max |
|---|---|---|---|---|---|---|
| LIME local weighted R² | 0.494 | 0.485 | 0.239–0.619 | 0.491 | 0.482 | 0.239–0.619 |
| \|LIME surrogate − black box\| at *x* | 0.093 | 0.090 | 0.017–0.193 | 0.100 | 0.099 | 0.010–0.203 |
| SHAP \|reconstruction error\| | 3.2 × 10⁻⁹ | 2.3 × 10⁻⁹ | 9 × 10⁻¹¹ – 1.2 × 10⁻⁸ | 3.2 × 10⁻⁹ | 2.1 × 10⁻⁹ | 5 × 10⁻¹¹ – 1.2 × 10⁻⁸ |
| Top-3 agreement | 0.356 | 0.333 | 0–0.667 | 0.380 | 0.333 | 0–1 |
| Directional agreement (where defined) | 0.313 (n = 24) | 0 | 0–1 | 0.302 (n = 43) | 0 | 0–1 |
| Directional agreement undefined | 6 of 30 | | | 7 of 50 | | |

- **SHAP is exact:** the reconstruction error is at the level of floating-point rounding, as local accuracy promises.
- **LIME fidelity is moderate to poor.** 19 of 30 observations are below R² 0.5, 11 are between 0.5 and 0.7, and
  **none reaches the 0.7 guideline** of Ch. 19 §2.6. The app shows a warning whenever R² < 0.7, which so far is
  every case.
- **Top-3 agreement** distribution (30): 0/3 in 6 cases, 1/3 in 16, 2/3 in 8, never 3/3 (one 3/3 case appears
  among the extra 20).
- **The methods agree on what matters globally.** `PAY_1` is in LIME's top 3 for 19 of 30 observations and in SHAP's
  for 23 of 30. Both also often list `PAY_AMT1`, `LIMIT_BAL` and `PAY_2`. Global mean |SHAP| on 500 test rows ranks
  PAY_1 (0.059), PAY_2 (0.022), LIMIT_BAL (0.019), PAY_AMT1 (0.013), PAY_3 (0.012) (`global_shap.png`).
- **Directional agreement is low**, and §3.1 shows why: the two signs answer different questions.

![global SHAP](../results/figures/global_shap.png)

### 3.1 Three representative cases (from the primary 30; selection rules in `03_evaluate_explanations.py`)

![cases](../results/figures/explanation_cases.png)
![ICE](../results/figures/case_ice_curves.png)

**Case 1: the best fidelity together with the strongest agreement (row 6788).** P(default) = 0.52; the true label
was no default. LIME R² = 0.571; top-3 agreement 2/3 (PAY_1, PAY_2 shared), directional agreement 2/2. *Absent pattern,
stated honestly:* the assignment asks for "high LIME fidelity". No observation exceeds R² 0.62, so this is the
**closest observed** case. Both methods say the same thing: being 2 months late in September (+0.258 SHAP) and in
August (+0.068) drives the risk. The customer sits at the edge of the step (status 2), so moving status up or down
really does change the prediction (the ICE curve goes from 0.42 at status 1 to 0.52 at 2). LIME's straight line
therefore has a real slope to find, and its sign agrees with SHAP's "above average" contribution.

**Case 2: low LIME fidelity (row 27287), R² = 0.239, the lowest of the 30.** P(default) = 0.105. The customer
paid in full (−1) for the last three months, with a NT$400,000 limit. **Investigation** (`case_investigation.json`):
the ICE curve for PAY_1 is flat at 0.10 for codes −2 to 0, then jumps to 0.51 at code 2. LIME perturbs each feature
by about ±1 training SD (SD of PAY_1 ≈ 1.1), so some samples cross the jump and most do not. A single plane cannot fit
such a cliff, which gives the low R². Changing the kernel width barely helped (R² 0.29 / 0.25 / 0.24 / 0.24 for
widths 1 / 2 / 3.52 / 6). *Hypothesis:* the problem is the step-shaped model plus a sampling spread fixed at 1 SD,
not the kernel size. PAY_1 is shared in both top-3 lists but with **opposite signs**: LIME +0.014 (a worse status
would raise the risk), SHAP −0.029 (this customer's status is better than average, so it lowers the risk). This is
exactly the "slope vs contribution" difference of Ch. 20 §2.7.

**Case 3: substantial disagreement (row 24884), top-3 agreement 0/3, directional n/a.** P(default) = 0.59. The
customer was 5, 4 and 3 months late in Sep/Aug/Jul. SHAP's top three are PAY_1 (+0.224), PAY_2 (+0.088) and
PAY_3 (+0.036). LIME's are MARRIAGE (−0.018), EDUCATION (−0.010) and BILL_AMT6 (+0.009), and LIME gives the
repayment statuses tiny weights. **Investigation:** the ICE curve for PAY_1 is a plateau (0.59–0.61) for codes 2–8, and
this customer sits in the middle of it. Locally, a small change in status changes almost nothing, so LIME correctly
reports a near-zero slope. SHAP compares the customer with an *average* customer (status ≈ 0), so being 5 months late
gets a large contribution. The categorical weights are of the same small size as real local effects (ICE for
MARRIAGE: 0.615 married, 0.591 single (this customer), 0.604 other). They rise to the top only because everything
else is flat. **Both explanations are "correct" for their own question.** They disagree because this customer is far
from average but on a flat part of the model, the "very safe applicant C" situation of Ch. 19 §2.11 in reverse. A
plausible extra factor is the strongly correlated bill amounts, among which LIME spreads small weights.

### 3.2 Seed stability (`seed_stability.json`, `lime_seed_stability.png`)

The observation was fixed by rule before running: the **first observation of the draw** (row 25807, P(default) = 0.317,
1 month late in September, 2 months late in August). LIME was rerun with seeds 0, 1, 2, 3 and 4, with everything else fixed.

| Seed | Top-3 (sign) | R² | Surrogate at *x* |
|---|---|---|---|
| 0 | PAY_1 (+), PAY_2 (+), PAY_AMT2 (−) | 0.619 | 0.403 |
| 1 | PAY_1 (+), PAY_2 (+), PAY_3 (+) | 0.623 | 0.405 |
| 2 | PAY_1 (+), PAY_2 (+), PAY_3 (+) | 0.621 | 0.404 |
| 3 | PAY_1 (+), PAY_2 (+), PAY_3 (+) | 0.628 | 0.407 |
| 4 | PAY_1 (+), PAY_2 (+), PAY_3 (+) | 0.622 | 0.404 |

- **PAY_1** is rank 1 in all 5 runs (weight 0.092 ± 0.001, coefficient of variation 1.1 %). **PAY_2** is rank 2 in all
  5 (CV 5.0 %). **PAY_3** is third in 4 of 5 runs (CV 7.0 %); **PAY_AMT2** is third in 1 of 5 (ranks 3–5 across runs).
- No feature changed sign. There are 2 distinct top-3 sets across the 5 runs.
- **Conclusion:** the top two features are very stable and the third is borderline. With 5,000 samples, LIME's seed
  noise is small *compared to its fidelity problem*. The R² stays near 0.62 whatever the seed, so a stable
  explanation can still be only moderately faithful. For comparison, SHAP's (deterministic) top-3 for this row is
  PAY_2, PAY_AMT1 and LIMIT_BAL, which again shows that slopes and contributions answer different questions.

![seed stability](../results/figures/lime_seed_stability.png)

### 3.3 What we conclude about the explanations

1. SHAP (TreeSHAP) is exact, deterministic and fast, so it is our primary explanation in the app.
2. LIME is reproducible per seed and fairly stable, but its straight line fits a step-shaped Random Forest only
   moderately (R² ≈ 0.5). Its weights are best read as "local sensitivity", with caution.
3. Low agreement is mostly a **difference in questions** (slope vs contribution), and it is largest for customers on
   a plateau of the model. Correlated features (bills, neighbouring statuses) add noise to the ranking.
4. Neither method shows causes. "Being late lowers your score" describes the model, not what would happen to the
   person (Ch. 19 §2.16, Ch. 20 §2.6).

---

## 4. Application and deployment

### 4.1 Interface (`reports/screenshots/`)

- **Header** with a three-step guide; **example profiles** (Low risk, Borderline, High risk: real *training*
  customers chosen by predicted risk, never test rows) and "Typical values" (training medians).
- **Form in four labelled groups:** profile, repayment status per month (drop-downs in plain words), bill amounts,
  amounts paid. Units are shown (NT$, years). There is one **Predict and explain** button.
- **Validation** (`src/validation.py`): required fields, whole numbers, allowed options, hard limits (e.g. age 18–100,
  payments ≥ 0). Errors appear **under the field** and in a summary, and the entries are kept. Values outside the
  training range give a warning ("the prediction is an extrapolation") but are allowed.
- **Results, in this order:** (1) predicted class, P(default) and P(no default), plus a gauge; (2) an automatically
  generated plain-language summary built from the actual SHAP numbers, with the LIME R² caution when relevant;
  (3) a SHAP waterfall (or bars) and LIME bars. Charts are interactive (hover), feature names include the customer's
  value, and direction is shown by ▲/▼ symbols and striped vs solid bars as well as colour; (4) an agreement panel and
  table; (5) an expandable **diagnostics** panel with every exact value and a JSON download; (6) a "how to read this /
  limits" section.
- A sidebar shows the model's test metrics and a **LIME seed** control, so users can watch stability themselves.
- The layout stacks into one column on phones (`08_mobile_result.png`).

| | |
|---|---|
| ![form](screenshots/01_input_form.png) | ![result](screenshots/03_result_top.png) |
| ![charts](screenshots/04_charts.png) | ![diagnostics](screenshots/06_diagnostics.png) |
| ![validation](screenshots/07_validation_errors.png) | ![mobile](screenshots/08_mobile_result.png) |

### 4.2 Architecture and MLOps

```
GitHub repo ──► Streamlit Community Cloud (free) ──► streamlit_app.py
                                                   │  at startup (cached): joblib.load(model_pipeline.joblib)
                                                   │                       feature_schema.json, explainer_config.json
                                                   │                       background_train.csv → SHAP TreeExplainer
                                                   └─ per request: validate → predict_proba → LIME (fresh, seeded)
                                                                   + TreeSHAP → agreement → narrative → charts
```

- **No retraining** at startup or per request: the app only loads `artifacts/`. Training lives in `scripts/02_train.py`.
- **Artifacts:** the fitted pipeline (preprocessing + Random Forest, 8.6 MB, joblib-compressed), the feature schema (order, labels,
  training ranges, medians), the explainer config, 2,000 background training rows (no target) and the example profiles.
  The full dataset is **not** bundled; the README explains how to download it, with its SHA-256.
- **Experiment records:** every CV configuration, the selection rule, the test metrics, run info with library
  versions, and the explanation results, all committed under `results/`.
- **Reproducibility:** fixed seeds, pinned `requirements.txt`, and a README covering retrieval, setup, each script,
  the app and deployment.
- **Tests:** `pytest` runs 11 checks: the positive-class mapping; SHAP reconstruction < 10⁻⁵ for every example;
  LIME surrogate = recomputed value; explanations for a "no default" prediction; LIME seed reproducibility; the
  agreement rules (including the undefined case); validation; and the Streamlit app itself run headless (load an
  example → predict; invalid input → errors shown, entries kept). **All 11 pass locally.**

### 4.3 Problems we met and how we solved them

| Problem | Fix |
|---|---|
| The build environment could not reach the UCI site | Downloaded the official zip manually; the README gives the URL and SHA-256 |
| shap 0.54 silently cut the SHAP background from 200 to 100 rows | Set the background to exactly 100 rows and documented it |
| LIME gave a different result for the same seed on a second click (its generator advances) | A fresh LIME explainer per request |
| Random Forest's parallel averaging gives ~10⁻¹⁸ differences between identical runs | Tests compare with a 10⁻¹² tolerance |
| Chart labels clipped; results appear below a long form | Wider chart margins and no clipping; a "Result ready ↓" toast |
| Pickled scikit-learn models need the same library versions | Pinned versions; choose Python 3.13 on Streamlit Cloud |
| Streamlit Cloud defaults to Python 3.14 | Set Python 3.13 under Advanced settings, matching the pickled artifacts |
| The repository was created with its own README, so the first push needed a merge | The project README replaced it in the first project commit |

### 4.4 What was verified, and where

Verified **locally**: all scripts run end to end; 11/11 tests pass; the app starts from the saved files only; the
high-risk, borderline and low-risk examples run through prediction, both explanations and agreement; invalid input is
blocked with the entries kept; the screenshots above come from that run.
**Deployment** (10 Dec 2026, Streamlit Community Cloud, Python 3.13, https://xai-credit-default.streamlit.app): the app built from the GitHub repo and started from the saved artifacts. The High-risk example re-run online gave exactly the local values: P(default) 0.7999, SHAP baseline 0.1829, reconstruction error 1.66 × 10⁻⁸, LIME R² 0.5634 (seed 0), top-3 agreement 2/3.

---

## 5. Limitations

- The data are from one Taiwanese bank in 2005. Patterns may not transfer to other times or places.
- The threshold of 0.5 gives low recall. A real use would set the threshold from the cost of missed defaults.
- LIME's fidelity is below the course's 0.7 guideline on every evaluated case, so its weights are indicative only.
- SHAP values depend on the 100-row background and on interventional sampling, which can create unrealistic
  combinations of correlated features (Ch. 20 §2.6).
- The group audit is a single descriptive check, and SEX is only one protected attribute.
- 30/50 explanations and 5 seeds are small samples. The summary statistics carry sampling noise.

## 6. Team contributions

| Member | Contributions |
|---|---|
| _[Name 1]_ | _[e.g. data cleaning, EDA, report §1]_ |
| _[Name 2]_ | _[e.g. modelling, tuning, evaluation]_ |
| _[Name 3]_ | _[e.g. LIME/SHAP, app, deployment]_ |

## 7. Declaration of AI tool use

We used **Claude (Anthropic)** as an implementation assistant. It wrote the first version of the code, ran the
experiments in a cloud workspace, and drafted this report and the viva guide from the actual result files. The team
_[describe: reviewed and ran the code, checked results against the files, edited the text, made the final decisions]_.
Every member has worked through the viva guide and can explain the pipeline, the results and their limitations.
_[Edit this statement so it accurately reflects what your team did.]_

## References

Yeh, I-C. & Lien, C. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of
default of credit card clients. *Expert Systems with Applications* 36(2), 2473–2480. Dataset: UCI ML Repository, id 350.
Ribeiro, Singh & Guestrin (2016), *"Why Should I Trust You?"* · Lundberg & Lee (2017), *A Unified Approach to
Interpreting Model Predictions* · Rudin (2019), *Stop Explaining Black Box Models…* · Course Chapters 19 and 20.
