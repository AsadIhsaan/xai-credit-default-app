# Viva guide (simple English)

Read this together as a team. Every answer is based on our own code and results files.

## 1. The project in 60 seconds

"We predict whether a credit-card customer will miss next month's payment, using the UCI Taiwan credit dataset:
29,965 customers and 22 inputs after cleaning. We compared an interpretable logistic regression with two black boxes,
Random Forest and XGBoost, using 5-fold cross-validation on the training data only. Random Forest won on CV ROC-AUC,
by a hair over XGBoost. On the held-out test set it scores ROC-AUC 0.774 against 0.717 for logistic regression.
The Streamlit app loads the saved model and, for one customer, shows the probability, a SHAP explanation, a LIME
explanation, their diagnostics and how much they agree. On 30 random test customers, SHAP reconstructs the prediction
exactly. LIME's local fit is only moderate (mean R² 0.49), and the two methods share on average about one of their
top-3 features. We investigated why: LIME measures a local slope, SHAP measures a contribution compared with an
average customer, and the model has a big step at '2 months late'."

## 2. Follow ONE customer through the whole system

Use the **High risk** example button in the app (screenshots 03–06).

1. **Input:** credit limit NT$100,000; age 39; graduate school; married; 2 months late in every month Sep–Apr; bills around NT$97–101K; small payments (NT$5 to NT$6,170).
2. **Validation** (`src/validation.py`): every field is a whole number within its limits, so nothing is blocked.
3. **Model** (`artifacts/model_pipeline.joblib`): the pipeline one-hot encodes EDUCATION and MARRIAGE (the trees get
   raw numbers for the rest), and 300 trees vote. **P(default) = 0.800**, P(no default) = 0.200, label = default
   (0.800 ≥ 0.5).
4. **SHAP** (`src/explain.py → shap()`): baseline φ₀ = **0.183** (the average prediction over 100 background
   customers). Contributions: Sep status +0.292, Aug +0.092, Jul +0.049, … Adding them all gives 0.800, the same
   as the model. **Reconstruction error ≈ 10⁻⁸.**
5. **LIME** (`lime()`): 5,000 fake customers around this one, weighted by closeness, then a straight-line fit.
   Top weights: Sep status +0.080, Aug +0.019, Amount paid Apr −0.011. **R² = 0.56** (below 0.7, so the app warns).
6. **Agreement:** LIME top 3 = {Sep, Aug, Paid Apr}; SHAP top 3 = {Sep, Aug, Jul}. Shared = 2 → **2/3**.
   Both shared features have the same sign → **directional 2/2**.
7. **Plain language:** built from the SHAP numbers ("pushing the risk up: repayment status Sep (+29.2 pts) …").

## 3. Likely questions, with our answers

**Q: How did you split the data, and why that way?**
Stratified 80/20 with seed 42, giving 23,972 training and 5,993 test rows, both 22.1 % defaults. The customers are
independent and from one time period, so a random split is fine; stratifying keeps the default rate equal. We removed
35 duplicate rows *before* splitting so the same profile cannot sit in both sets.

**Q: How do you know there is no data leakage?**
(1) The scaler and the one-hot encoder are steps inside a sklearn `Pipeline`, so in cross-validation they are fitted on
the training folds only. (2) Tuning, model choice and the threshold used only training-data CV; the test set was used
once, at the end. (3) No feature is recorded after the outcome: all inputs are Apr–Sep 2005, the target is October.
(4) Duplicates were removed before the split.

**Q: Why ROC-AUC for selection, and not accuracy?**
Only 22 % of customers default, so "nobody defaults" already gets 77.9 % accuracy. ROC-AUC measures ranking quality
without choosing a threshold.

**Q: Why Random Forest when XGBoost has the same test score?**
We wrote the rule before testing: pick the black box with the best mean CV ROC-AUC. RF had 0.7865, XGBoost 0.7860.
The difference is far smaller than the fold-to-fold SD (≈ 0.008), so they are equally good. We followed our rule
instead of picking after seeing the test results.

**Q: Is the black box worth losing interpretability?**
It gains about +0.06 AUC over plain logistic regression. But logistic regression with the repayment codes one-hot
encoded already reaches 0.769 in CV, closing about 70 % of the gap. For real lending we would argue for the
interpretable model (Rudin's argument, Ch. 19 §2.3). We deployed the RF because the assignment requires a black box.

**Q: What exactly do LIME and SHAP explain?**
The same number: the model's **probability of default (class 1)**, on the probability scale, even when the predicted
label is "no default". The tests check that both methods' "model prediction" equals `predict_proba[:, 1]`.

**Q: What is LIME's local fidelity R²?**
LIME fits a weighted straight line to the model's answers on 5,000 perturbed customers. R² says how much of the
model's variation in that neighbourhood the line explains, weighted by closeness. 1 = perfect copy; below 0.7 the
course says not to trust it. We also show the line's prediction *at the customer itself* next to the real
model's prediction. We checked that this value is the surrogate evaluated at x (difference ≤ 10⁻¹⁶).

**Q: Why is LIME's R² so low (mean 0.49, never above 0.62)?**
A Random Forest is made of steps, and our data has a real step: the default rate jumps from ~34 % to ~69 % at
"2 months late". A straight line cannot follow a cliff. LIME perturbs each feature by about one SD, so some fake
customers cross the step and some do not. Changing the kernel width hardly changed R² (case 2: 0.29 → 0.24), so the
problem is the model's shape, not the setting.

**Q: What is SHAP reconstruction, and why is the error ~10⁻⁹?**
SHAP's promise (local accuracy) is: baseline + sum of contributions = the model's output. We compute
φ₀ + Σφⱼ and compare it with `predict_proba[:, 1]`. TreeSHAP is exact for trees, so the only error is computer
rounding.

**Q: How do you map one-hot columns back to the original features?**
SHAP values add up, so EDUCATION's value = the sum of the SHAP values of its one-hot columns (same for MARRIAGE).
LIME works on the 22 original features directly, with EDUCATION and MARRIAGE declared categorical.

**Q: How is top-3 agreement computed?**
Rank each method's features by absolute value, take the top 3 of each, count the overlap and divide by 3. Ties are
broken by the fixed feature order. Directional agreement = among the shared features, the share with the same sign.
If nothing is shared, it is "undefined" (that happened in 6 of 30).

**Q: Why do LIME and SHAP disagree so often?**
They answer different questions. LIME: "if this value went *up* a little, would the risk rise?" (a slope).
SHAP: "is this value pushing the customer *above or below the average* customer?" Example, case 3: the customer is
5 months late, on the flat top of the step. A small change does nothing, so LIME's slope ≈ 0, but compared with an
average customer it is a big push up, so SHAP gives +0.22. Both are right for their own question.

**Q: What did the seed stability test show?**
One fixed test customer, LIME rerun with seeds 0–4. Sep and Aug status were rank 1 and 2 every time (variation 1 %
and 5 %). Third place was Jul status 4 times and Paid Aug once. No sign flipped; R² stayed 0.62–0.63. So LIME is
stable here, but stable is not the same as faithful.

**Q: Why did you choose those three cases?**
By rules written in the code before looking: case 1 = the highest R² among the cases with the best agreement;
case 2 = the lowest R²; case 3 = the lowest agreement. No case reached "high" fidelity (≥ 0.7), and we say so.

**Q: Does the app retrain?**
No. It only loads `artifacts/`. Training is in `scripts/02_train.py`. The LIME explainer is rebuilt per request from
saved background rows (cheap, and it keeps seeds reproducible). The SHAP explainer is built once at startup and cached.

**Q: What are the limits of these explanations?**
They describe the model, not the real world (not causal). LIME's fit is moderate. SHAP depends on the background
sample, and correlated features (the six bills) can share credit. The data is from Taiwan in 2005.

**Q: Is the model fair?**
SEX is not an input. On the test set, recall is 34 % for men vs 36 % for women and the false-positive rate is
5.8 % vs 4.5 %. That is a small gap but only one check; other features (age, marriage) could be proxies.

## 4. Numbers to remember

| | |
|---|---|
| Rows / features | 29,965 / 22 (35 duplicates, ID and SEX removed) |
| Default rate | 22.1 % |
| CV ROC-AUC: LR / RF / XGB | 0.724 / 0.787 / 0.786 |
| Test ROC-AUC: LR / RF / XGB | 0.717 / 0.774 / 0.774 |
| RF test recall / precision at 0.5 | 35.2 % / 66.6 % |
| LIME R² (30): mean / median | 0.49 / 0.48 (max 0.62) |
| SHAP reconstruction error | ~3 × 10⁻⁹ |
| Top-3 agreement (30): mean | 0.36 |
| Directional agreement (30) | 0.31, undefined in 6 |
