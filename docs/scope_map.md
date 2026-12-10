# Scope map: what we used, where it comes from, what it satisfies

Rule we followed: use the simplest technique covered in the course that meets each requirement.
Where the assignment demands something the chapters do not cover in detail, we used the minimum and explain it in plain English (marked **outside Ch. 19–20**).

| Technique / decision | Where it appears in the course | Assignment requirement it satisfies |
|---|---|---|
| Stratified 80/20 train–test split, fixed seed | DataCamp *End-to-End ML* (train/test split); Ch. 19 §2.6 ("measure on held-out data") | §1 held-out test set, no leakage |
| Preprocessing inside a sklearn `Pipeline` (StandardScaler, OneHotEncoder), refit on each CV fold | DataCamp *End-to-End ML* (pipelines) | §1 "no data leakage during preprocessing or tuning" |
| Logistic regression as interpretable baseline | Ch. 19 §2.3 ("fit an interpretable baseline first"); Ch. 14 regression | §1 interpretable baseline |
| Random Forest and XGBoost as black boxes | Ch. 19 §2.3–2.7 (RF black box), Ch. 16 / Ch. 20 §2.5 (boosted trees, XGBoost named) | §1 at least two black-box models |
| 5-fold stratified CV grid search, ROC-AUC as selection metric | DataCamp *End-to-End ML* (cross-validation, grid search) | §1 systematic hyperparameter experiments |
| ROC-AUC, PR-AUC, log loss, Brier, accuracy, balanced accuracy, precision, recall, F1, confusion matrix | DataCamp *End-to-End ML* (classification metrics) | §1 suitable metrics for a 22 % positive class |
| Accuracy vs interpretability discussion (Rudin's argument) | Ch. 19 §2.3 "Is there really a trade-off?" | §1 trade-off discussion |
| LIME, continuous version: perturb around *x*, Gaussian kernel, weighted linear surrogate | Ch. 19 §2.12–2.15 (zone, kernel width `0.75√p`, local R²) | §2 LIME explanation |
| LIME local weighted fidelity R², surrogate prediction at *x* vs black-box prediction | Ch. 19 §2.6, §2.14 (local R², "local model predicts 0.641 at A against 0.650") | §2 LIME diagnostics |
| SHAP with TreeExplainer, interventional, background = 100 training rows | Ch. 20 §2.3–2.6 (background data, TreeSHAP, interventional SHAP) | §2 SHAP explanation |
| SHAP baseline, reconstruction `φ0 + Σφj`, absolute error, stated scale | Ch. 20 §2.4 (local accuracy), §2.5 ("Mind the scale") | §2 SHAP diagnostics |
| `model_output="probability"` so SHAP is on the probability scale, same as LIME | Ch. 20 §2.5 (log-odds vs probability) + **outside Ch. 19–20: the shap argument name** | §2 "both methods explain the same model output" |
| Summing one-hot SHAP values back to the original feature | Ch. 20 §2.4 (additivity / local accuracy makes the sum valid) | §2 "map back to the original input features" |
| Top-3 agreement and directional agreement | Ch. 20 §2.7 (LIME vs SHAP compared, "if two methods disagree, investigate") | §2 agreement across methods |
| Stability over 5 seeds (mean, SD, coefficient of variation, sign changes) | Ch. 19 §2.15, §2.17 (worked 5-run stability example) | §3 seed stability check |
| Mean \|SHAP\| bar + beeswarm on test rows | Ch. 20 §2.4 "From local to global", §2.5 plots | Report: global picture |
| Group-outcome audit by SEX (SEX not a model input) | Ch. 19 §2.2 ("removing the sensitive column does not remove the bias"), Problem 7 | Report: limitations / responsible use |
| Streamlit app loading saved `joblib` pipeline, never retraining | DataCamp *End-to-End ML* (saving models, deployment) | §2 web app, §4 MLOps |
| Pinned `requirements.txt`, README, saved experiment records, tests | DataCamp *End-to-End ML*; **outside Ch. 19–20: `pytest` and Streamlit's AppTest, used only to check the app works** | §4 basic MLOps |

## Deliberate simplifications

- **No class-weighting or threshold tuning.** The label uses the standard 0.5 cut-off (as in Ch. 19). The app always shows the probability. The report discusses the low recall at 0.5.
- **No counterfactuals, PDP/ICE or permutation importance.** They are in the chapters but not required. SHAP's global summary already covers the global view.
- **XGBoost** is the only library not in scikit-learn. It is named in Ch. 20 as a TreeSHAP model. Random Forest is the second black box.
