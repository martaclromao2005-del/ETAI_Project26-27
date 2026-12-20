"""
Client interface + commercial dashboard (ETAI 2026/27 - Everything & Then Some).

Run from the project root, after `python main.py` has saved the models:
    streamlit run app.py

It follows the same path as main.py (load_data -> prepare_dataset -> split_features_target) and uses the
fitted pipelines saved in models/. It never retrains anything.
"""
import json
import os
import sys
from datetime import date
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.data import load_data  # noqa: E402
from src.preprocessing import prepare_dataset, split_features_target  # noqa: E402

st.set_page_config(page_title="Everything & Then Some", page_icon="📦", layout="wide")

# ----------------------------------------------------------------------------- style
ORANGE, DARK, SOFT, GREY = "#FF7518", "#2B2B2B", "#FFC49B", "#6B6B6B"
SEG_KEY, SEG_KEEP, SEG_WIN = "Key accounts", "Maintain", "Win back"
SEG_COLORS = {SEG_KEY: ORANGE, SEG_KEEP: SOFT, SEG_WIN: DARK}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Amatic+SC:wght@700&display=swap');
.hero-title {{ font-family: 'Amatic SC', cursive; font-weight: 700; font-size: 5.2rem; line-height: 0.95;
              color: {ORANGE}; margin: 0.2rem 0 0.4rem 0; }}
.hero-sub {{ font-family: Arial, Helvetica, sans-serif; font-weight: 700; font-size: 1.35rem; color: #111;
            margin-bottom: 0.8rem; }}
.hero-band {{ background: {ORANGE}; color: white; text-align: center; font-family: Arial, Helvetica, sans-serif;
             font-weight: 700; font-size: 1.15rem; padding: 0.55rem 0; margin-bottom: 1rem; }}
.sec {{ display: inline-block; font-family: Arial, Helvetica, sans-serif; font-weight: 700; font-size: 1.5rem;
       color: #111; border-bottom: 4px solid {ORANGE}; padding-bottom: 4px; margin: 1.2rem 0 0.9rem 0; }}
.card {{ background: #FFF6EE; border: 1px solid #F3DCC8; border-left: 6px solid {ORANGE}; border-radius: 10px;
        padding: 14px 18px; margin-bottom: 14px; }}
.card-label {{ font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: {GREY}; font-weight: 700; }}
.card-value {{ font-size: 2rem; font-weight: 700; color: #1E1E1E; line-height: 1.25; }}
.card-note {{ font-size: 0.85rem; color: {GREY}; }}
.card ul {{ margin: 0.4rem 0 0 1.1rem; padding: 0; color: #1E1E1E; }}
button[data-baseweb="tab"] {{ font-weight: 700; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)


def card(label: str, value: str, note: str = "") -> str:
    return (f'<div class="card"><div class="card-label">{label}</div><div class="card-value">{value}</div>'
            f'<div class="card-note">{note}</div></div>')


# Fields the user can edit (first matching raw column name is used; fields that do not exist are skipped)
CURRENT_FIELDS = {
    "Total amount due (€)": ["total_amount_due", "Total a Pagar"],
    "Shipping (€)": ["shipping_cost", "Total Portes"],
    "Line discount (€)": ["line_discount", "Total Desc_ Linha"],
    "Global discount (€)": ["global_discount", "Total Desc_ Global"],
    "Number of lines": ["detail_count", "N_ Detalhes"],
    "Number of invoices": ["invoice_count_current_purchase"],
}
HISTORY_FIELDS = {
    "Previous purchases": ["prior_purchase_count"],
    "Purchases, last 30 days": ["purchase_count_30d"],
    "Purchases, last 90 days": ["purchase_count_90d"],
    "Purchases, last 180 days": ["purchase_count_180d"],
    "Purchases, last 365 days": ["purchase_count_365d"],
    "Spend, last 30 days (€)": ["spend_30d"],
    "Spend, last 90 days (€)": ["spend_90d"],
    "Spend, last 180 days (€)": ["spend_180d"],
    "Spend, last 365 days (€)": ["spend_365d"],
    "Days since previous purchase": ["days_since_previous_purchase"],
}
FEATURE_LABELS = {
    "purchase_count_30d": "Purchases, last 30 days", "purchase_count_90d": "Purchases, last 90 days",
    "purchase_count_180d": "Purchases, last 180 days", "purchase_count_365d": "Purchases, last 365 days",
    "spend_30d": "Spend, last 30 days", "spend_90d": "Spend, last 90 days", "spend_180d": "Spend, last 180 days",
    "spend_365d": "Spend, last 365 days", "prior_purchase_count": "Previous purchases",
    "prior_total_spend": "Total spend so far", "customer_tenure_days": "Customer tenure (days)",
    "days_since_previous_purchase": "Days since previous purchase", "prior_mean_gap_days": "Usual gap between purchases (days)",
    "prior_std_gap_days": "Variation of the gap between purchases", "recency_score": "Recency score",
    "purchase_rate": "Purchase rate", "overdue_ratio": "Overdue ratio (late vs. usual rhythm)",
    "purchase_frequency": "Purchase frequency", "spend_volatility": "Spend volatility",
    "spend_per_year": "Spend per year", "avg_spend_per_purchase": "Average spend per purchase",
    "prior_mean_purchase_value": "Average past purchase value", "prior_std_purchase_value": "Variation of past purchase value",
    "prior_min_purchase_value": "Smallest past purchase", "prior_max_purchase_value": "Largest past purchase",
    "current_vs_prior_mean": "Current vs. usual purchase value", "spend_ratio_90_365": "Spend ratio (90 vs. 365 days)",
    "total_amount_due": "Current purchase amount", "shipping_cost": "Shipping cost", "line_discount": "Line discount",
    "global_discount": "Global discount", "discount_rate": "Discount rate", "margin_rate": "Margin rate",
    "detail_count": "Lines in this purchase", "invoice_count_current_purchase": "Invoices in this purchase",
    "value_per_invoice": "Value per invoice", "spend_per_detail": "Spend per line",
    "is_first_purchase": "First purchase", "has_shipping": "Has shipping", "has_discount": "Has discount",
    "purchase_month": "Month of purchase", "purchase_dayofweek": "Day of week", "payment_type": "Payment type",
    "salesperson": "Salesperson", "transport_method": "Transport method", "document_series": "Document series",
    "postal_area": "Postal area",
}


def pretty(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").capitalize())


# ----------------------------------------------------------------------------- loading and predicting
@st.cache_resource(show_spinner="Loading models and data...")
def load_everything():
    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    models_dir = Path((config.get("output") or {}).get("models_dir", "models"))
    clf_path, reg_path, thr_path = (models_dir / n for n in ("classifier.joblib", "regressor.joblib", "threshold.json"))
    missing = [p.name for p in (clf_path, reg_path, thr_path) if not p.exists()]
    if missing:
        return {"error": f"Missing in {models_dir}/: {', '.join(missing)}. Run `python main.py` first."}
    with open(thr_path) as f:
        threshold = float(json.load(f)["threshold"])
    d = config["data"]
    df_train, df_test, clients = load_data(d["train_path"], d["test_path"], d["clients_path"])
    return {
        "config": config, "clf": joblib.load(clf_path), "reg": joblib.load(reg_path), "threshold": threshold,
        "df_train": df_train, "df_test": df_test, "clients": clients,
        "all_raw": pd.concat([df_train, df_test], ignore_index=True),
    }


def build_features(ctx: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """Raw purchase rows -> the model inputs, exactly as in the batch prediction of main.py."""
    prepared = prepare_dataset(raw.copy(), ctx["clients"], ctx["config"], training=False)
    X, _, _ = split_features_target(prepared, ctx["config"]["data"])
    return X


def predict_features(ctx: dict, X: pd.DataFrame) -> pd.DataFrame:
    proba = ctx["clf"].predict_proba(X)[:, 1]
    spend = np.clip(np.asarray(ctx["reg"].predict(X), dtype=float), 0, None)
    out = pd.DataFrame({"prob_return": proba, "returns": (proba >= ctx["threshold"]).astype(int),
                        "spend_if_returns": spend})
    out["expected_spend"] = out["prob_return"] * out["spend_if_returns"]       # probability x predicted spend
    return out


def predict_rows(ctx: dict, raw: pd.DataFrame) -> pd.DataFrame:
    return predict_features(ctx, build_features(ctx, raw))


def spend_cutoff(scored: pd.DataFrame) -> float:
    """Key accounts = predicted to return AND in the top quartile of predicted spend among returners."""
    return float(scored.loc[scored["returns"] == 1, "spend_if_returns"].quantile(0.75))


@st.cache_data(show_spinner="Scoring every purchase in test.csv...")
def score_test() -> pd.DataFrame:
    ctx = load_everything()
    cfg = ctx["config"]["data"]
    preds = predict_rows(ctx, ctx["df_test"])
    base = ctx["df_test"].reset_index(drop=True)
    id_cols = [c for c in (cfg["id_column"], cfg["customer_column"], cfg["date_column"]) if c in base.columns]
    scored = pd.concat([base[id_cols], preds], axis=1)
    scored["segment"] = np.select([scored["returns"] == 0, scored["spend_if_returns"] >= spend_cutoff(scored)],
                                  [SEG_WIN, SEG_KEY], default=SEG_KEEP)
    return scored


# ----------------------------------------------------------------------------- explanations (Shapley values)
@st.cache_resource(show_spinner=False)
def load_background(n_rows: int = 150) -> pd.DataFrame:
    """Reference purchases for the explanation: a sample of the (cleaned) training rows."""
    ctx = load_everything()
    prepared = prepare_dataset(ctx["df_train"].copy(), ctx["clients"], ctx["config"], training=True)
    X, _, _ = split_features_target(prepared, ctx["config"]["data"])
    return X.sample(min(n_rows, len(X)), random_state=42).reset_index(drop=True)


def shapley_values(predict_fn, x_row: pd.DataFrame, background: pd.DataFrame, n_pairs: int = 25, seed: int = 42):
    """
    Shapley values of one purchase, estimated by random permutations (the idea behind SHAP, model-agnostic).
    For each random order of the features, start from a reference purchase and switch the features to this
    purchase's values one at a time; the change in the prediction at each step is that feature's contribution.
    Averaged over many orders (each order is also used in reverse). Contributions add up to
    prediction(this purchase) - average prediction of the reference purchases.
    """
    cols = list(x_row.columns)
    n = len(cols)
    rng = np.random.default_rng(seed)
    perms = []
    for _ in range(n_pairs):
        p = rng.permutation(n)
        perms += [p, p[::-1]]
    perms = np.array(perms)                                            # (M, n): feature order of each pass
    m = len(perms)
    bg = background.iloc[np.repeat(rng.integers(0, len(background), n_pairs), 2)].reset_index(drop=True)
    rank = np.empty_like(perms)                                        # rank[i, j]: when feature j is switched in pass i
    rank[np.arange(m)[:, None], perms] = np.arange(n)[None, :]
    steps = np.arange(n + 1)
    data = {}
    for j, col in enumerate(cols):
        take_x = rank[:, j][:, None] < steps[None, :]                  # (M, n+1)
        x_val = np.empty((1, 1), dtype=object)
        x_val[0, 0] = x_row.iloc[0, j]
        mixed = np.where(take_x, x_val, bg[col].to_numpy(dtype=object)[:, None])
        series = pd.Series(mixed.ravel())
        try:
            series = series.astype(x_row[col].dtype)
        except (TypeError, ValueError):
            pass
        data[col] = series
    f = np.asarray(predict_fn(pd.DataFrame(data)), dtype=float).reshape(m, n + 1)
    phi = np.zeros(n)
    np.add.at(phi, perms, f[:, 1:] - f[:, :-1])
    return pd.Series(phi / m, index=cols), float(f[:, 0].mean()), float(f[:, -1].mean())


@st.cache_data(show_spinner=False)
def explain_cached(task: str, x_row: pd.DataFrame):
    ctx, bg = load_everything(), load_background()
    if task == "classification":
        def fn(d):
            return ctx["clf"].predict_proba(d)[:, 1]
    else:
        def fn(d):
            return ctx["reg"].predict(d)
    return shapley_values(fn, x_row, bg)


def fmt_value(v) -> str:
    if pd.isna(v):
        return "missing"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    try:
        f = float(v)
        return f"{f:,.0f}" if abs(f) >= 100 else f"{f:,.2f}"
    except (TypeError, ValueError):
        return str(v)


def explanation_chart(phi: pd.Series, x_row: pd.DataFrame, base: float, pred: float, task: str, top: int = 8):
    if task == "classification":
        scale, axis_title = 100.0, "Effect on the probability of returning (percentage points)"
        title, sub = "Why this probability?", (f"Average purchase: {base:.0%}  →  this purchase: {pred:.0%}. "
                                               "Orange pushes it up, dark pushes it down.")
        text = lambda v: f"{v:+.1f} pts"
    else:
        scale, axis_title = 1.0, "Effect on the predicted spend (€)"
        title, sub = "Why this spend?", (f"Average purchase: €{base:,.0f}  →  this purchase: €{pred:,.0f} (if they return). "
                                         "Orange pushes it up, dark pushes it down.")
        text = lambda v: f"{'+' if v >= 0 else '−'}€{abs(v):,.0f}"
    s = (phi * scale).sort_values(key=np.abs, ascending=False).head(top)
    df = pd.DataFrame({"label": [f"{pretty(f)} = {fmt_value(x_row.iloc[0][f])}" for f in s.index],
                       "effect": s.values, "text": [text(v) for v in s.values]})
    order = df["label"].tolist()
    base_chart = alt.Chart(df).encode(y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=300)))
    bars = base_chart.mark_bar().encode(
        x=alt.X("effect:Q", title=axis_title, scale=alt.Scale(padding=45)),
        color=alt.condition(alt.datum.effect > 0, alt.value(ORANGE), alt.value(DARK)),
        tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("text:N", title="Effect")])
    pos = base_chart.transform_filter(alt.datum.effect >= 0).mark_text(align="left", dx=4, fontWeight="bold").encode(
        x="effect:Q", text="text:N")
    neg = base_chart.transform_filter(alt.datum.effect < 0).mark_text(align="right", dx=-4, fontWeight="bold").encode(
        x="effect:Q", text="text:N")
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color="#999").encode(x="z:Q")
    return alt.layer(bars, pos, neg, zero).properties(
        title=alt.TitleParams(title, subtitle=sub, anchor="start", fontSize=16, subtitleColor=GREY), height=30 * top + 40)


# ----------------------------------------------------------------------------- input helpers
def find_col(df: pd.DataFrame, names: list):
    return next((n for n in names if n in df.columns), None)


def customer_template(ctx: dict, customer_id) -> pd.DataFrame:
    """The customer's latest purchase in the data: gives the history fields; the user edits the current purchase."""
    cfg = ctx["config"]["data"]
    rows = ctx["all_raw"][ctx["all_raw"][cfg["customer_column"]] == customer_id]
    order = pd.to_datetime(rows[cfg["date_column"]], errors="coerce").sort_values()
    return rows.loc[[order.index[-1]]].copy()


def new_customer_template(ctx: dict) -> pd.DataFrame:
    """A real first purchase (no history), with a customer id that is not in clientes.csv."""
    cfg = ctx["config"]["data"]
    col = find_col(ctx["df_train"], ["prior_purchase_count"])
    first = ctx["df_train"][ctx["df_train"][col] == 0] if col else ctx["df_train"].iloc[0:0]
    row = (first if len(first) else ctx["df_test"]).iloc[[0]].copy()
    ids, cust = ctx["all_raw"][cfg["customer_column"]], cfg["customer_column"]
    if pd.api.types.is_numeric_dtype(ids):
        known = [ids.max()]
        if cust in ctx["clients"].columns and pd.api.types.is_numeric_dtype(ctx["clients"][cust]):
            known.append(ctx["clients"][cust].max())
        row[cust] = int(max(known)) + 1
    else:
        row[cust] = "NEW_CUSTOMER"
    return row


def number_fields(row: pd.DataFrame, fields: dict, key_prefix: str):
    idx = row.index[0]
    for label, names in fields.items():
        col = find_col(row, names)
        if col is None:
            continue
        current = pd.to_numeric(row.at[idx, col], errors="coerce")
        value = st.number_input(label, value=float(0 if pd.isna(current) else current), step=1.0,
                                key=f"{key_prefix}_{col}")
        if pd.isna(current) and value == 0.0:
            continue                                    # a missing value stays missing unless the user types one
        row.at[idx, col] = value


def date_field(row: pd.DataFrame, date_col: str, key_prefix: str):
    idx = row.index[0]
    current = pd.to_datetime(row.at[idx, date_col], errors="coerce")
    chosen = st.date_input("Purchase date", value=current.date() if pd.notna(current) else date.today(),
                           key=f"{key_prefix}_date")
    if pd.api.types.is_datetime64_any_dtype(row[date_col]):
        row[date_col] = pd.Timestamp(chosen)
    else:
        row[date_col] = chosen.isoformat()


# ----------------------------------------------------------------------------- app
ctx = load_everything()
if "error" in ctx:
    st.error(ctx["error"])
    st.stop()
cfg_data = ctx["config"]["data"]
thr = ctx["threshold"]

st.markdown('<div class="hero-title">Everything &amp; Then Some</div>'
            '<div class="hero-sub">Will They Return, and How Much Will They Spend?</div>'
            '<div class="hero-band">ETAI 2026/27 · Group 23</div>', unsafe_allow_html=True)

tab_client, tab_business, tab_explain = st.tabs(["Client Interface", "Commercial Overview", "Explainability"])

# ============================================================ Tab 1: Client Interface
with tab_client:
    section("Client Interface")
    st.caption("Pick a customer, adjust the purchase, and get both predictions for the next 90 days.")
    mode = st.radio("Customer type", ["Existing customer", "New customer (first purchase)"], horizontal=True)
    if mode == "Existing customer":
        customers = sorted(ctx["all_raw"][cfg_data["customer_column"]].dropna().unique().tolist())
        customer = st.selectbox("Customer", customers)
        row = customer_template(ctx, customer)
        st.caption("The history comes from this customer's latest purchase in the data. Edit the current purchase below.")
        key_prefix = f"old_{customer}"
    else:
        row = new_customer_template(ctx)
        st.caption("A customer with no history and no record in clientes.csv.")
        key_prefix = "new"

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("**Current purchase**")
        date_field(row, cfg_data["date_column"], key_prefix)
        number_fields(row, CURRENT_FIELDS, key_prefix)
        st.caption("Other monetary values (gross, net, tax, cost) stay as in the base record.")
        if mode == "Existing customer":
            with st.expander("Customer history (advanced, to test what-if scenarios)"):
                number_fields(row, HISTORY_FIELDS, key_prefix)
    row = row.astype(object).infer_objects()

    with right:
        st.markdown("**Prediction for the next 90 days**")
        X_row = build_features(ctx, row)
        res = predict_features(ctx, X_row).iloc[0]
        cutoff = spend_cutoff(score_test())
        r1, r2, r3 = st.columns(3)
        r1.markdown(card("Return probability", f"{res.prob_return:.1%}", f"Threshold {thr:.2f}"), unsafe_allow_html=True)
        r2.markdown(card("Decision", "Will return" if res.returns else "Will not return",
                         "Predicted by the classifier"), unsafe_allow_html=True)
        r3.markdown(card("Predicted spend", f"€{res.spend_if_returns:,.0f}" if res.returns else "—",
                         "Next 90 days" if res.returns else f"If they returned: €{res.spend_if_returns:,.0f}"),
                    unsafe_allow_html=True)
        st.progress(float(res.prob_return))
        if res.returns:
            st.caption(f"Expected spend (probability × predicted spend): €{res.expected_spend:,.0f}")
            if res.spend_if_returns >= cutoff:
                st.success("Key account: prioritise for retention and dedicated account management.")
            else:
                st.info("Maintain: normal follow-up.")
        else:
            st.warning("Win back: at risk of not returning. Consider an incentive.")

    section("Why this prediction?")
    if st.toggle("Explain this prediction (takes a few seconds)"):
        with st.spinner("Computing the explanation..."):
            phi_c, base_c, pred_c = explain_cached("classification", X_row)
            phi_r, base_r, pred_r = explain_cached("regression", X_row)
        e1, e2 = st.columns(2, gap="large")
        e1.altair_chart(explanation_chart(phi_c, X_row, base_c, pred_c, "classification"), width="stretch")
        e2.altair_chart(explanation_chart(phi_r, X_row, base_r, pred_r, "regression"), width="stretch")
        st.caption("Shapley values (the idea behind SHAP), estimated by random permutations against 150 reference "
                   "purchases from the training data. The bars show the 8 features with the largest effect for this purchase.")

# ============================================================ Tab 2: Commercial Overview
with tab_business:
    scored = score_test()
    cutoff = spend_cutoff(scored)
    n = len(scored)
    win = scored[scored["segment"] == SEG_WIN]
    key = scored[scored["segment"] == SEG_KEY]
    total_expected = scored["expected_spend"].sum()
    top_n = max(1, int(np.ceil(0.10 * n)))
    concentration = scored["expected_spend"].nlargest(top_n).sum() / total_expected if total_expected else 0.0

    section("Key numbers")
    k1, k2, k3 = st.columns(3)
    k1.markdown(card("Predicted return rate", f"{scored['returns'].mean():.0%}",
                     f"{int(scored['returns'].sum()):,} of {n:,} purchases are predicted to return"), unsafe_allow_html=True)
    k2.markdown(card("Expected revenue, 90 days", f"€{total_expected:,.0f}",
                     "Sum of probability × predicted spend"), unsafe_allow_html=True)
    k3.markdown(card("Win-back potential", f"€{win['spend_if_returns'].sum():,.0f}",
                     "What predicted non-returners would spend if we brought them back"), unsafe_allow_html=True)
    k4, k5, k6 = st.columns(3)
    k4.markdown(card("Purchases at risk", f"{len(win):,}",
                     f"{len(win) / n:.0%} of purchases are predicted not to return"), unsafe_allow_html=True)
    k5.markdown(card("Key accounts", f"{len(key):,}",
                     f"Predicted to return and spend €{cutoff:,.0f} or more (top quarter)"), unsafe_allow_html=True)
    k6.markdown(card("Revenue concentration", f"{concentration:.0%}",
                     f"Share of expected revenue from the top 10% of purchases ({top_n:,})"), unsafe_allow_html=True)

    section("Who is likely to come back, and what is it worth?")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        tmp = scored.assign(bin_start=(np.floor(scored["prob_return"] / 0.05) * 0.05).clip(upper=0.95).round(2))
        hist = tmp.groupby(["bin_start", "returns"]).size().reset_index(name="n")
        hist["bin_end"] = hist["bin_start"] + 0.05
        hist["Decision"] = hist["returns"].map({1: "Predicted to return", 0: "Predicted not to return"})
        bars = alt.Chart(hist).mark_bar().encode(
            x=alt.X("bin_start:Q", bin="binned", title="Probability of returning within 90 days",
                    axis=alt.Axis(format="%")),
            x2="bin_end:Q", y=alt.Y("n:Q", title="Number of purchases"),
            color=alt.Color("Decision:N", scale=alt.Scale(domain=["Predicted to return", "Predicted not to return"],
                                                          range=[ORANGE, DARK]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("bin_start:Q", title="From", format=".0%"), alt.Tooltip("bin_end:Q", title="To", format=".0%"),
                     alt.Tooltip("Decision:N"), alt.Tooltip("n:Q", title="Purchases")])
        rule = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(color="black", strokeDash=[5, 4], size=2).encode(x="t:Q")
        label = alt.Chart(pd.DataFrame({"t": [thr], "text": [f"Decision threshold {thr:.0%}"]})).mark_text(
            align="left", dx=6, dy=-4, baseline="top", fontWeight="bold").encode(x="t:Q", text="text:N",
                                                                                y=alt.value(4))
        st.altair_chart(alt.layer(bars, rule, label).properties(
            title=alt.TitleParams("How confident is the model that each purchase returns?", anchor="start", fontSize=16,
                                  subtitle="Each bar counts purchases with that probability. Right of the dashed line = predicted to return.",
                                  subtitleColor=GREY), height=320), width="stretch")
    with g2:
        seg = scored.groupby("segment").agg(purchases=("segment", "size"), revenue=("expected_spend", "sum")).reset_index()
        seg["label"] = seg["purchases"].map(lambda v: f"{v:,} purchases")
        order = [SEG_KEY, SEG_KEEP, SEG_WIN]
        sb = alt.Chart(seg).encode(x=alt.X("segment:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)))
        bars2 = sb.mark_bar().encode(
            y=alt.Y("revenue:Q", title="Expected revenue, next 90 days (€)"),
            color=alt.Color("segment:N", scale=alt.Scale(domain=list(SEG_COLORS), range=list(SEG_COLORS.values())),
                            legend=None),
            tooltip=[alt.Tooltip("segment:N", title="Action"), alt.Tooltip("purchases:Q", title="Purchases"),
                     alt.Tooltip("revenue:Q", title="Expected revenue (€)", format=",.0f")])
        text2 = sb.mark_text(dy=-8, fontWeight="bold").encode(y="revenue:Q", text="label:N")
        st.altair_chart(alt.layer(bars2, text2).properties(
            title=alt.TitleParams("Where does the expected revenue come from?", anchor="start", fontSize=16,
                                  subtitle="Expected revenue and number of purchases for each commercial action.",
                                  subtitleColor=GREY), height=320), width="stretch")

    ymax = float(scored["spend_if_returns"].max()) * 1.08
    pts = alt.Chart(scored[[cfg_data["customer_column"], "prob_return", "spend_if_returns", "segment"]]).mark_circle(
        size=55, opacity=0.65).encode(
        x=alt.X("prob_return:Q", title="Probability of returning", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("spend_if_returns:Q", title="Predicted spend if they return (€)", scale=alt.Scale(type="sqrt", domain=[0, ymax])),
        color=alt.Color("segment:N", scale=alt.Scale(domain=list(SEG_COLORS), range=list(SEG_COLORS.values())),
                        legend=alt.Legend(orient="bottom", title="Commercial action")),
        tooltip=[alt.Tooltip(f"{cfg_data['customer_column']}:N", title="Customer"),
                 alt.Tooltip("prob_return:Q", title="Return probability", format=".0%"),
                 alt.Tooltip("spend_if_returns:Q", title="Spend if returns (€)", format=",.0f"),
                 alt.Tooltip("segment:N", title="Action")])
    vline = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(color="black", strokeDash=[5, 4]).encode(x="x:Q")
    hline = alt.Chart(pd.DataFrame({"y": [cutoff]})).mark_rule(color="black", strokeDash=[5, 4]).encode(y="y:Q")
    labels = alt.Chart(pd.DataFrame({
        "x": [0.02, min(thr + 0.02, 0.9), min(thr + 0.02, 0.9)], "y": [ymax * 0.97, ymax * 0.97, cutoff * 0.6],
        "text": ["WIN BACK: unlikely to return", "KEY ACCOUNTS: likely to return, high spend",
                 "MAINTAIN: likely to return, lower spend"]})).mark_text(
        align="left", fontSize=12, fontWeight="bold", color="#444").encode(x="x:Q", y="y:Q", text="text:N")
    st.altair_chart(alt.layer(pts, vline, hline, labels).properties(
        title=alt.TitleParams("Action map: every purchase by return probability and predicted spend", anchor="start",
                              fontSize=16, subtitle="Dashed lines: decision threshold (vertical) and the top-quarter spend "
                                                    "limit (horizontal). Hover a point to see the customer.",
                              subtitleColor=GREY), height=420), width="stretch")

    section("Priority customers")
    cust_col, date_col = cfg_data["customer_column"], cfg_data["date_column"]

    def priority_view(df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame({"Customer": df[cust_col].astype(str).values})
        if date_col in df.columns:
            out["Date"] = pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d").values
        out["Return probability"] = df["prob_return"].values
        out["Spend if returns"] = df["spend_if_returns"].values
        return out

    cfg_cols = {
        "Return probability": st.column_config.ProgressColumn("Return probability", min_value=0.0, max_value=1.0,
                                                              format="percent"),
        "Spend if returns": st.column_config.NumberColumn("Spend if returns", format="€%.0f"),
    }
    p1, p2 = st.columns(2, gap="large")
    with p1:
        st.markdown("**Top 10 to retain: key accounts**")
        st.caption("Predicted to return, ranked by expected spend.")
        st.dataframe(priority_view(key.sort_values("expected_spend", ascending=False).head(10)), hide_index=True,
                     column_config=cfg_cols)
    with p2:
        st.markdown("**Top 10 to win back**")
        st.caption("Predicted not to return, ranked by how much they would spend.")
        st.dataframe(priority_view(win.sort_values("spend_if_returns", ascending=False).head(10)), hide_index=True,
                     column_config=cfg_cols)
    st.download_button("Download the full action list (CSV)", scored.to_csv(index=False).encode("utf-8"),
                       "action_list.csv", "text/csv")

    section("Final models")
    m1, m2 = st.columns(2, gap="large")
    m1.markdown(
        '<div class="card"><div class="card-label">Classification · Will the customer come back within 90 days?</div>'
        '<div class="card-value">Oblique Random Forest</div><ul>'
        f'<li>Test set: ROC AUC 0.812 · F1 0.787</li><li>Decision threshold: {thr:.2f}</li>'
        '<li>All 50 features, tuned with nested time-series cross-validation</li></ul></div>', unsafe_allow_html=True)
    m2.markdown(
        '<div class="card"><div class="card-label">Regression · How much will a returning customer spend?</div>'
        '<div class="card-value">XGBoost + RFE</div><ul>'
        '<li>Test set: RMSE €2,204 · MAE €1,160 · R² 0.514</li><li>38 of 50 features kept by RFE</li>'
        '<li>Trained only on customers who returned</li></ul></div>', unsafe_allow_html=True)
    st.caption("Both predictions are coherent: the spend is reported only for purchases the classifier predicts will "
               "return, and expected spend = probability × predicted spend. Test set = latest 15% of the labelled purchases, "
               "used once (Notebooks/DECISIONS.md).")

# ============================================================ Tab 3: Explainability (global)
with tab_explain:
    section("Global explanations")
    st.caption("Which features matter most across all customers. Generated by main.py / src.explanation.")
    shap_dir = Path((ctx["config"].get("explain") or {}).get("output_dir", "results/shap"))
    images = (sorted(p for p in shap_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
              if shap_dir.exists() else [])
    if not images:
        st.info(f"No plots in {shap_dir}/ yet. Run `python main.py` with explain.enabled: true, "
                f"or `python -m src.explanation`.")
    else:
        reg_imgs = [p for p in images if "reg" in p.name.lower() or "spend" in p.name.lower()]
        clf_imgs = [p for p in images if p not in reg_imgs]
        for title, group in (("Classification: will they return?", clf_imgs), ("Regression: how much will they spend?", reg_imgs)):
            if group:
                st.markdown(f"**{title}**")
                cols = st.columns(2)
                for i, path in enumerate(group):
                    cols[i % 2].image(str(path), caption=path.stem, width="stretch")
