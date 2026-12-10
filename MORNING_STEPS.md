# Status (10 Dec, 18:20)

Done: pushed to GitHub and deployed at https://xai-credit-default.streamlit.app (verified online).
Still yours: team names, contributions and the AI-use declaration in `reports/REPORT.md` / `REPORT.docx` (sections 6 and 7).

---

# What's left for you (about 10–15 minutes)

Everything is built, trained, evaluated and tested. Only publishing needs your accounts.

## 1. Push to GitHub

1. Go to https://github.com/new. Name the repository `xai-credit-default-app`, make it **Public**, and **don't** add a
   README or .gitignore (we already have them). Click **Create repository**.
2. Open **Command Prompt** in this folder (in File Explorer, click the address bar, type `cmd`, press Enter) and run
   the commands below, replacing `YOUR_USERNAME`:

```bat
git init
git add .
git commit -m "Explainable credit default app: models, LIME/SHAP evaluation, Streamlit app, report"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/xai-credit-default-app.git
git push -u origin main
```

If Git isn't installed, get it from https://git-scm.com/download/win. Alternatively, on the new repository's page,
choose **uploading an existing file** and drag in everything *except* the `data/raw` zip.

> The dataset zip and the assignment PDF in this folder are excluded by `.gitignore` (the README tells others how to
> download the data). To re-run the experiments on your PC, move the zip into `data/raw/` first.
> `artifacts/model_pipeline.joblib` is 8.6 MB, joblib-compressed, which is fine for GitHub (limit 100 MB).

## 2. Deploy on Streamlit Community Cloud (free)

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app → Deploy a public app from GitHub**. Choose your repo, branch `main`, main file
   `streamlit_app.py`.
3. Open **Advanced settings** and set Python to **3.13**. This matters: the saved model was created with 3.13 and the
   pinned library versions.
4. Click **Deploy**. The first build takes a few minutes. Then press **High risk → Predict and explain** to check it works.

## 3. Finish the report (`reports/REPORT.md`)

- Paste the two links at the top and in §4.4 (deployment verified: date, and the result of the High-risk example online).
- Fill in team names, contributions (§6) and adjust the AI-use declaration (§7) so it is accurate.
- If you need Word/PDF: open `REPORT.md` in VS Code / Typora, or use https://pandoc.org (`pandoc REPORT.md -o REPORT.docx`),
  **run from inside `reports/`** so the images are found.

## If the deployed app fails to start

- *"No module named …"*: check that `requirements.txt` is in the repo root.
- *Unpickling / version error*: you are probably not on Python 3.13; change it in app settings → **Reboot**.
- Anything else: copy the log from **Manage app** (bottom right) and ask me.
