"""Automatically generated plain-language summary of one explanation."""
from .config import THRESHOLD, pretty_name

R2_GOOD = 0.7   # Chapter 19 rule of thumb: do not trust a local surrogate below 0.7


def _describe(feature, value, display):
    return f"{pretty_name(feature)} ({display.get(feature, value)})"


def plain_language(res: dict, x_row: dict, display: dict) -> dict:
    """Return {'headline', 'bullets', 'caution'} built only from the actual numbers."""
    p = res["p_default"]
    label = "likely to default" if res["label"] == 1 else "not likely to default"
    headline = (f"The model estimates a **{p:.0%} chance of default** next month, so it classifies "
                f"this customer as **{label}** (cut-off {THRESHOLD:.0%}).")

    shap_v = res["shap"]["values"]
    ev = res["shap"]["expected_value"]
    top = sorted(shap_v, key=lambda f: -abs(shap_v[f]))[:3]
    bullets = [f"An average customer in the reference sample gets about **{ev:.0%}**."]
    up = [f for f in top if shap_v[f] > 0]
    down = [f for f in top if shap_v[f] < 0]
    if up:
        bullets.append("Pushing the risk **up**: " + ", ".join(
            f"{_describe(f, x_row[f], display)} (+{shap_v[f]*100:.1f} pts)" for f in up) + ".")
    if down:
        bullets.append("Pulling the risk **down**: " + ", ".join(
            f"{_describe(f, x_row[f], display)} ({shap_v[f]*100:.1f} pts)" for f in down) + ".")

    ag = res["agreement"]
    shared = [pretty_name(f) for f in ag["shared"]]
    if ag["topk_agreement"] >= 2 / 3:
        bullets.append(f"The two explanation methods largely agree on the main factors "
                       f"({', '.join(shared)}).")
    elif shared:
        bullets.append(f"The two methods only partly agree: they share {', '.join(shared)} "
                       f"among their top three.")
    else:
        bullets.append("The two methods point to **different** main factors, so treat the "
                       "explanation with care.")

    caution = []
    r2 = res["lime"]["r2"]
    if r2 < R2_GOOD:
        caution.append(f"LIME's simple local model only matches the real model moderately well here "
                       f"(fit R² = {r2:.2f}, below the 0.7 guideline), so LIME's bars are a rough guide.")
    caution.append("These numbers describe how *this model* reached its estimate. They do not prove "
                   "that changing a factor would change the real outcome, and they are not financial advice.")
    return {"headline": headline, "bullets": bullets, "caution": caution}
