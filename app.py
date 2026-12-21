"""
Client interface + commercial dashboard (ETAI 2026/27 - Everything & Then Some).

Run from the project root, after `python main.py` has saved the models:
    streamlit run app.py

Four pages:
  Client Interface     one purchase (typed in or from a JSON file): predictions + waterfall explanation
  Commercial Overview  all purchases of test.csv, with filters and the customer clusters (open-ended part 1)
  Errors               reliability by customer type (open-ended part 2: results/open_ended/*.csv)
  Explainability       global SHAP / permutation plots from results/shap/

It follows the same path as main.py (load_data -> prepare_dataset -> split_features_target) and uses the
fitted pipelines saved in models/. It never retrains anything.
"""
import json
import os
import sys
from datetime import date, datetime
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
alt.data_transformers.disable_max_rows()

# ----------------------------------------------------------------------------- style
ORANGE, DARK, GREY = "#FF7518", "#2B2B2B", "#6B6B6B"
HV, GP, AR, LP = "High Value", "Growth Potential", "At Risk", "Low Priority"      # clusters of open_ended.py
CLUSTERS = {
    HV: ("Likely to return, high spend", ORANGE),
    GP: ("Likely to return, lower spend", "#FFB070"),
    AR: ("Unlikely to return, high spend", DARK),
    LP: ("Unlikely to return, lower spend", "#B5B5B5"),
}
CLUSTER_SCALE = alt.Scale(domain=list(CLUSTERS), range=[v[1] for v in CLUSTERS.values()])

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Amatic+SC:wght@700&display=swap');
.block-container {{ padding-top: 3.2rem; max-width: 1150px; }}
.hero-title {{ font-family: 'Amatic SC', cursive; font-weight: 700; font-size: 3.6rem; line-height: 1.15;
              color: {ORANGE}; margin: 0; }}
.hero-sub {{ font-family: Arial, Helvetica, sans-serif; font-weight: 700; font-size: 1.05rem; color: #111;
            margin-bottom: 0.5rem; }}
.hero-band {{ background: {ORANGE}; color: white; text-align: center; font-family: Arial, Helvetica, sans-serif;
             font-weight: 700; font-size: 0.95rem; padding: 0.35rem 0; margin-bottom: 0.6rem; }}
.sec {{ display: inline-block; font-family: Arial, Helvetica, sans-serif; font-weight: 700; font-size: 1.2rem;
       color: #111; border-bottom: 3px solid {ORANGE}; padding-bottom: 2px; margin: 0.6rem 0 0.6rem 0; }}
.card {{ background: #FFF6EE; border: 1px solid #F3DCC8; border-left: 5px solid {ORANGE}; border-radius: 8px;
        padding: 8px 14px; margin-bottom: 8px; }}
.card-label {{ font-size: 0.68rem; letter-spacing: 0.07em; text-transform: uppercase; color: {GREY}; font-weight: 700; }}
.card-value {{ font-size: 1.55rem; font-weight: 700; color: #1E1E1E; line-height: 1.25; }}
.card-note {{ font-size: 0.78rem; color: {GREY}; }}
.mini {{ background: #FAFAFA; border: 1px solid #EEE; border-left: 5px solid #CCC; border-radius: 8px;
        padding: 6px 12px; margin-bottom: 8px; font-size: 0.85rem; line-height: 1.35; }}
.mini span {{ color: {GREY}; font-size: 0.78rem; }}
button[data-baseweb="tab"] {{ font-weight: 700; }}
</style>
""", unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)


def card(label: str, value: str, note: str = "") -> str:
    return (f'<div class="card"><div class="card-label">{label}</div><div class="card-value">{value}</div>'
            f'<div class="card-note">{note}</div></div>')


# Fields of the current purchase shown in the form (first matching raw column name is used)
CURRENT_FIELDS = {
    "Total amount due (€)": ["total_amount_due", "Total a Pagar"],
    "Shipping (€)": ["shipping_cost", "Total Portes"],
    "Line discount (€)": ["line_discount", "Total Desc_ Linha"],
    "Global discount (€)": ["global_discount", "Total Desc_ Global"],
    "Number of lines": ["detail_count", "N_ Detalhes"],
}
HISTORY_FIELDS = {
    "Previous purchases": ["prior_purchase_count"],
    "Invoices in this purchase": ["invoice_count_current_purchase"],
    "Purchases, 30 days": ["purchase_count_30d"],
    "Purchases, 90 days": ["purchase_count_90d"],
    "Purchases, 180 days": ["purchase_count_180d"],
    "Purchases, 365 days": ["purchase_count_365d"],
    "Spend, 30 days (€)": ["spend_30d"],
    "Spend, 90 days (€)": ["spend_90d"],
    "Spend, 180 days (€)": ["spend_180d"],
    "Spend, 365 days (€)": ["spend_365d"],
    "Days since last purchase": ["days_since_previous_purchase"],
}
FEATURE_LABELS = {
    "purchase_count_30d": "Purchases, last 30 days", "purchase_count_90d": "Purchases, last 90 days",
    "purchase_count_180d": "Purchases, last 180 days", "purchase_count_365d": "Purchases, last 365 days",
    "spend_30d": "Spend, last 30 days", "spend_90d": "Spend, last 90 days", "spend_180d": "Spend, last 180 days",
    "spend_365d": "Spend, last 365 days", "prior_purchase_count": "Previous purchases",
    "prior_total_spend": "Total spend so far", "customer_tenure_days": "Customer tenure (days)",
    "days_since_previous_purchase": "Days since last purchase", "prior_mean_gap_days": "Usual gap between purchases",
    "prior_std_gap_days": "Variation of the purchase gap", "recency_score": "Recency score",
    "purchase_rate": "Purchase rate", "overdue_ratio": "Overdue ratio", "purchase_frequency": "Purchase frequency",
    "spend_volatility": "Spend volatility", "spend_per_year": "Spend per year",
    "avg_spend_per_purchase": "Average spend per purchase", "prior_mean_purchase_value": "Average past purchase",
    "prior_std_purchase_value": "Variation of past purchases", "prior_min_purchase_value": "Smallest past purchase",
    "prior_max_purchase_value": "Largest past purchase", "current_vs_prior_mean": "Current vs. usual purchase",
    "spend_ratio_90_365": "Spend ratio 90 vs. 365 days", "total_amount_due": "Current purchase amount",
    "shipping_cost": "Shipping cost", "line_discount": "Line discount", "global_discount": "Global discount",
    "discount_rate": "Discount rate", "margin_rate": "Margin rate", "detail_count": "Lines in this purchase",
    "invoice_count_current_purchase": "Invoices in this purchase", "value_per_invoice": "Value per invoice",
    "spend_per_detail": "Spend per line", "is_first_purchase": "First purchase", "has_shipping": "Has shipping",
    "has_discount": "Has discount", "purchase_month": "Month of purchase", "purchase_dayofweek": "Day of week",
    "payment_type": "Payment type", "salesperson": "Salesperson", "transport_method": "Transport method",
    "document_series": "Document series", "postal_area": "Postal area", "island": "Island",
    "municipality": "Municipality", "city": "City", "commercial_region": "Commercial region",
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


def assign_cluster(prob, spend, threshold: float, median_spend: float) -> np.ndarray:
    """The four clusters of open_ended.py: probability threshold x median predicted spend."""
    prob, spend = np.asarray(prob, dtype=float), np.asarray(spend, dtype=float)
    return np.select([(prob >= threshold) & (spend >= median_spend), (prob >= threshold) & (spend < median_spend),
                      (prob < threshold) & (spend >= median_spend)], [HV, GP, AR], default=LP)


LOCATION_CANDIDATES = ["postal_area"]        # a feature of the models (island, city... are dropped as redundant)


def find_location(ctx: dict, raw: pd.DataFrame, X: pd.DataFrame):
    """The location feature of the models (postal area), from the model inputs."""
    cust = ctx["config"]["data"]["customer_column"]
    clients = ctx["clients"]
    for name in LOCATION_CANDIDATES:
        s = None
        if name in X.columns:
            s = X[name]
        elif name in raw.columns:
            s = raw[name]
        elif name in clients.columns and cust in clients.columns and cust in raw.columns:
            s = raw[cust].map(clients.drop_duplicates(cust).set_index(cust)[name])
        if s is not None and 2 <= s.nunique() <= 80:
            return name, s.fillna("Unknown").astype(str).reset_index(drop=True)
    return None, None


@st.cache_data(show_spinner="Scoring every purchase in test.csv...")
def score_test() -> dict:
    ctx = load_everything()
    cfg = ctx["config"]["data"]
    raw = ctx["df_test"].reset_index(drop=True)
    X = build_features(ctx, raw).reset_index(drop=True)
    preds = predict_features(ctx, X)
    id_cols = [c for c in (cfg["id_column"], cfg["customer_column"]) if c in raw.columns]
    scored = pd.concat([raw[id_cols], preds], axis=1)
    median = float(scored["spend_if_returns"].median())
    scored["cluster"] = assign_cluster(scored["prob_return"], scored["spend_if_returns"], ctx["threshold"], median)
    scored["first_purchase"] = (pd.to_numeric(X["is_first_purchase"], errors="coerce")
                                if "is_first_purchase" in X.columns else np.nan)
    scored["tenure_years"] = (pd.to_numeric(X["customer_tenure_days"], errors="coerce") / 365.25
                              if "customer_tenure_days" in X.columns else np.nan)
    loc_name, loc = find_location(ctx, raw, X)
    scored["location"] = loc.values if loc is not None else None
    return {"df": scored, "median": median, "location_name": loc_name}


# ----------------------------------------------------------------------------- explanation (Shapley values)
@st.cache_resource(show_spinner=False)
def load_background(n_rows: int = 100) -> pd.DataFrame:
    """Reference purchases for the explanation: a sample of the (cleaned) training rows."""
    ctx = load_everything()
    prepared = prepare_dataset(ctx["df_train"].copy(), ctx["clients"], ctx["config"], training=True)
    X, _, _ = split_features_target(prepared, ctx["config"]["data"])
    return X.sample(min(n_rows, len(X)), random_state=42).reset_index(drop=True)


def shapley_values(predict_fn, x_row: pd.DataFrame, background: pd.DataFrame, n_pairs: int = 20, seed: int = 42):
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
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return "missing"
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    try:
        f = float(v)
        return f"{f:,.0f}" if abs(f) >= 100 else f"{f:,.2f}"
    except (TypeError, ValueError):
        return str(v)


def waterfall_chart(phi: pd.Series, x_row: pd.DataFrame, base: float, task: str, top: int = 6):
    """Waterfall: average purchase -> the biggest feature effects -> this purchase."""
    if task == "classification":
        scale, title, axis_title = 100.0, "Why this return probability?", "Probability of returning (%)"
        total = lambda v: f"{v:.0f}%"
        step = lambda v: f"{v:+.1f} pts"
    else:
        scale, title, axis_title = 1.0, "Why this spend?", "Predicted spend if they return (€)"
        total = lambda v: f"€{v:,.0f}"
        step = lambda v: f"{'+' if v >= 0 else '−'}€{abs(v):,.0f}"
    s = (phi * scale).sort_values(key=np.abs, ascending=False)
    cum = base * scale
    rows = [{"label": "Average purchase", "start": 0.0, "end": cum, "kind": "Total", "text": total(cum)}]
    for feature, v in s.head(top).items():
        rows.append({"label": f"{pretty(feature)} = {fmt_value(x_row.iloc[0][feature])}", "start": cum,
                     "end": cum + v, "kind": "Raises" if v >= 0 else "Lowers", "text": step(v)})
        cum += v
    if len(s) > top:
        v = float(s.iloc[top:].sum())
        rows.append({"label": f"{len(s) - top} other features", "start": cum, "end": cum + v,
                     "kind": "Raises" if v >= 0 else "Lowers", "text": step(v)})
        cum += v
    rows.append({"label": "This purchase", "start": 0.0, "end": cum, "kind": "Total", "text": total(cum)})
    df = pd.DataFrame(rows)
    df["xmax"] = df[["start", "end"]].max(axis=1)
    order = df["label"].tolist()
    lo, hi = min(0.0, float(df[["start", "end"]].min().min())), float(df["xmax"].max())
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=12, labelOverlap=False))
    colors = alt.Scale(domain=["Total", "Raises", "Lowers"], range=["#9A9A9A", ORANGE, DARK])
    bars = alt.Chart(df).mark_bar(size=22).encode(
        y=y, x=alt.X("start:Q", title=axis_title, scale=alt.Scale(domain=[lo, hi + (hi - lo) * 0.2], nice=False)),
        x2="end:Q", color=alt.Color("kind:N", scale=colors, legend=None),
        tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("text:N", title="Effect")])
    text = alt.Chart(df).mark_text(align="left", dx=5, fontWeight="bold", fontSize=12).encode(
        y=y, x="xmax:Q", text="text:N")
    return alt.layer(bars, text).properties(
        title=alt.TitleParams(title, anchor="start", fontSize=15), height=38 * len(df) + 50)


# ----------------------------------------------------------------------------- input helpers
def find_col(df: pd.DataFrame, names: list):
    return next((n for n in names if n in df.columns), None)


def customer_template(ctx: dict, customer_id) -> pd.DataFrame:
    """The customer's latest purchase in the data: gives the history fields; the user edits the current purchase."""
    cfg = ctx["config"]["data"]
    rows = ctx["all_raw"][ctx["all_raw"][cfg["customer_column"]] == customer_id]
    order = pd.to_datetime(rows[cfg["date_column"]], errors="coerce").sort_values()
    return rows.loc[[order.index[-1]]].copy().astype(object)


def new_customer_template(ctx: dict) -> pd.DataFrame:
    """A real first purchase (no history), with a customer id that is not in clientes.csv."""
    cfg = ctx["config"]["data"]
    col = find_col(ctx["df_train"], ["prior_purchase_count"])
    first = ctx["df_train"][ctx["df_train"][col] == 0] if col else ctx["df_train"].iloc[0:0]
    row = (first if len(first) else ctx["df_test"]).iloc[[0]].copy().astype(object)
    ids, cust = ctx["all_raw"][cfg["customer_column"]], cfg["customer_column"]
    if pd.api.types.is_numeric_dtype(ids):
        known = [ids.max()]
        if cust in ctx["clients"].columns and pd.api.types.is_numeric_dtype(ctx["clients"][cust]):
            known.append(ctx["clients"][cust].max())
        row[cust] = int(max(known)) + 1
    else:
        row[cust] = "NEW_CUSTOMER"
    return row


def num_input(container, label: str, row: pd.DataFrame, names: list, key: str):
    col = find_col(row, names)
    if col is None:
        return
    idx = row.index[0]
    current = pd.to_numeric(row.at[idx, col], errors="coerce")
    value = container.number_input(label, value=float(0 if pd.isna(current) else current), step=1.0, key=key)
    if pd.isna(current) and value == 0.0:
        return                                          # a missing value stays missing unless the user types one
    row.at[idx, col] = value


def date_input(container, row: pd.DataFrame, date_col: str, key: str):
    idx = row.index[0]
    original = row.at[idx, date_col]
    current = pd.to_datetime(original, errors="coerce")
    chosen = container.date_input("Purchase date", value=current.date() if pd.notna(current) else date.today(), key=key)
    row[date_col] = pd.Timestamp(chosen) if isinstance(original, (pd.Timestamp, datetime)) else chosen.isoformat()


def to_jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if v is None or (not isinstance(v, (list, dict)) and pd.isna(v)):
            out[k] = None
        elif isinstance(v, (datetime, date)):
            out[k] = str(v)[:10]
        elif isinstance(v, np.bool_):
            out[k] = bool(v)
        elif isinstance(v, np.integer):
            out[k] = int(v)
        elif isinstance(v, np.floating):
            out[k] = float(v)
        else:
            out[k] = v if isinstance(v, (int, float, str, bool)) else str(v)
    return out


def apply_json(row: pd.DataFrame, payload: dict, mapping: dict):
    """Write the JSON fields into the template row. Keys may be the raw column, its English name, any case."""
    inverse = {v: k for k, v in (mapping or {}).items()}
    lower = {str(c).lower(): c for c in row.columns}
    idx, unmatched = row.index[0], []
    for key, value in payload.items():
        if key in row.columns:
            col = key
        elif inverse.get(key) in row.columns:
            col = inverse[key]
        else:
            col = lower.get(str(key).lower())
        if col is None:
            unmatched.append(key)
            continue
        row.at[idx, col] = np.nan if value is None else value
    return row, unmatched


def manual_inputs(ctx: dict):
    cfg = ctx["config"]["data"]
    r1, r2 = st.columns(4), st.columns(4)
    mode = r1[0].selectbox("Customer type", ["Existing customer", "New customer"])
    if mode == "Existing customer":
        customer = r1[1].selectbox("Customer", sorted(ctx["all_raw"][cfg["customer_column"]].dropna().unique().tolist()))
        row, prefix = customer_template(ctx, customer), f"old_{customer}"
    else:
        r1[1].text_input("Customer", "New (first purchase)", disabled=True)
        row, prefix = new_customer_template(ctx), "new"
    date_input(r1[2], row, cfg["date_column"], f"{prefix}_date")
    slots = [r1[3], r2[0], r2[1], r2[2], r2[3]]
    for slot, (label, names) in zip(slots, CURRENT_FIELDS.items()):
        num_input(slot, label, row, names, f"{prefix}_{label}")
    if mode == "Existing customer":
        with st.expander("Customer history (optional, for what-if tests)"):
            cols = st.columns(4)
            for i, (label, names) in enumerate(HISTORY_FIELDS.items()):
                num_input(cols[i % 4], label, row, names, f"{prefix}_h_{label}")
    return row


def json_inputs(ctx: dict):
    cfg = ctx["config"]["data"]
    c1, c2 = st.columns([3, 1])
    upload = c1.file_uploader("Customer JSON", type="json", label_visibility="collapsed")
    example = to_jsonable(new_customer_template(ctx).iloc[0].to_dict())
    c2.download_button("Download example JSON", json.dumps(example, indent=2), "example_customer.json",
                       "application/json", width="stretch")
    if upload is None:
        st.caption("Upload a JSON file with the purchase (same fields as test.csv). Fields left out use a first-purchase template.")
        return None
    try:
        payload = json.load(upload)
    except ValueError:
        st.error("This file is not valid JSON.")
        return None
    if isinstance(payload, list):
        payload = payload[0] if payload else {}
    if not isinstance(payload, dict):
        st.error("The JSON must be one object with the purchase fields.")
        return None
    customer = payload.get(cfg["customer_column"])
    known = customer is not None and bool(ctx["all_raw"][cfg["customer_column"]].eq(customer).any())
    row = customer_template(ctx, customer) if known else new_customer_template(ctx)
    row, unmatched = apply_json(row, payload, cfg.get("column_mapping"))
    st.caption(f"{len(payload) - len(unmatched)} fields read from the file"
               f"{' (existing customer: history loaded)' if known else ''}.")
    if unmatched:
        st.warning("Ignored unknown fields: " + ", ".join(map(str, unmatched[:8])))
    return row


# ----------------------------------------------------------------------------- page 1: Client Interface
def render_client(ctx: dict):
    section("Client Interface")
    with st.container(border=True):
        method = st.radio("Input", ["Enter by hand", "Upload JSON"], horizontal=True, label_visibility="collapsed")
        row = manual_inputs(ctx) if method == "Enter by hand" else json_inputs(ctx)
    if row is None:
        return
    row = row.astype(object).infer_objects()
    X_row = build_features(ctx, row)
    res = predict_features(ctx, X_row).iloc[0]
    scored = score_test()
    cluster = assign_cluster([res.prob_return], [res.spend_if_returns], ctx["threshold"], scored["median"])[0]

    k = st.columns(4)
    k[0].markdown(card("Return probability", f"{res.prob_return:.1%}", f"Threshold {ctx['threshold']:.2f}"),
                  unsafe_allow_html=True)
    k[1].markdown(card("Decision", "Will return" if res.returns else "Will not return", f"Cluster: {cluster}"),
                  unsafe_allow_html=True)
    k[2].markdown(card("Predicted spend", f"€{res.spend_if_returns:,.0f}" if res.returns else "—",
                       "Next 90 days" if res.returns else f"If they returned: €{res.spend_if_returns:,.0f}"),
                  unsafe_allow_html=True)
    k[3].markdown(card("Expected spend", f"€{res.expected_spend:,.0f}", "Probability × spend"), unsafe_allow_html=True)

    with st.spinner("Explaining this prediction..."):
        phi_c, base_c, _ = explain_cached("classification", X_row)
        phi_r, base_r, _ = explain_cached("regression", X_row)
    w1, w2 = st.columns(2, gap="large")
    w1.altair_chart(waterfall_chart(phi_c, X_row, base_c, "classification"), width="stretch")
    w2.altair_chart(waterfall_chart(phi_r, X_row, base_r, "regression"), width="stretch")
    st.caption("Orange raises the prediction, dark lowers it. Shapley values (the idea behind SHAP) against "
               "100 reference purchases; the 6 biggest effects are shown.")


# ----------------------------------------------------------------------------- page 2: Commercial Overview
def apply_filters(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    section("Filters")
    mask = pd.Series(True, index=df.index)
    with st.container(border=True):
        f = st.columns(4)
        ctype = f[0].selectbox("Customer type", ["All", "First purchase", "Returning customer"])
        if ctype != "All":
            mask &= df["first_purchase"] == (1 if ctype == "First purchase" else 0)
        if meta["location_name"]:
            places = f[1].multiselect(pretty(meta["location_name"]), sorted(df["location"].dropna().unique()),
                                      placeholder="All")
            if places:
                mask &= df["location"].isin(places)
        if df["tenure_years"].notna().any():
            t_lo, t_hi = float(np.floor(df["tenure_years"].min())), float(np.ceil(df["tenure_years"].max()))
            if t_hi > t_lo:
                lo, hi = f[2].slider("Years as a customer", t_lo, t_hi, (t_lo, t_hi), step=0.5)
                if (lo, hi) != (t_lo, t_hi):
                    mask &= df["tenure_years"].between(lo, hi)
        s_hi = float(np.ceil(df["spend_if_returns"].max() / 100) * 100)
        lo, hi = f[3].slider("Predicted spend (€)", 0.0, s_hi, (0.0, s_hi), step=100.0)
        if (lo, hi) != (0.0, s_hi):
            mask &= df["spend_if_returns"].between(lo, hi)
    return df[mask]


def render_business(ctx: dict):
    meta = score_test()
    full, thr, median = meta["df"], ctx["threshold"], meta["median"]
    df = apply_filters(full, meta)
    if df.empty:
        st.warning("No purchases match these filters.")
        return

    section("Key numbers")
    at_risk = df[df["returns"] == 0]
    k = st.columns(4)
    k[0].markdown(card("Predicted return rate", f"{df['returns'].mean():.0%}",
                       f"{int(df['returns'].sum()):,} of {len(df):,} purchases"), unsafe_allow_html=True)
    k[1].markdown(card("Expected revenue", f"€{df['expected_spend'].sum():,.0f}", "Next 90 days"),
                  unsafe_allow_html=True)
    k[2].markdown(card("Win-back potential", f"€{at_risk['spend_if_returns'].sum():,.0f}",
                       f"{len(at_risk):,} purchases predicted not to return"), unsafe_allow_html=True)
    k[3].markdown(card("Purchases in view", f"{len(df):,}", f"{len(df) / len(full):.0%} of the test file"),
                  unsafe_allow_html=True)

    section("Customer clusters")
    left, right = st.columns([2, 1], gap="large")
    with left:
        pts = alt.Chart(df[[ctx["config"]["data"]["customer_column"], "prob_return", "spend_if_returns", "cluster"]]).mark_circle(
            size=45, opacity=0.65).encode(
            x=alt.X("prob_return:Q", title="Probability of returning", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%")),
            y=alt.Y("spend_if_returns:Q", title="Predicted spend if they return (€)", scale=alt.Scale(type="sqrt")),
            color=alt.Color("cluster:N", scale=CLUSTER_SCALE, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip(f"{ctx['config']['data']['customer_column']}:N", title="Customer"),
                     alt.Tooltip("prob_return:Q", title="Return probability", format=".0%"),
                     alt.Tooltip("spend_if_returns:Q", title="Spend if returns (€)", format=",.0f"),
                     alt.Tooltip("cluster:N", title="Cluster")])
        vline = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(color="black", strokeDash=[5, 4]).encode(x="x:Q")
        hline = alt.Chart(pd.DataFrame({"y": [median]})).mark_rule(color="black", strokeDash=[5, 4]).encode(y="y:Q")
        st.altair_chart(alt.layer(pts, vline, hline).properties(height=360), width="stretch")
        st.caption(f"Dashed lines: probability threshold ({thr:.0%}) and median predicted spend (€{median:,.0f}).")
    with right:
        for name, (desc, color) in CLUSTERS.items():
            part = df[df["cluster"] == name]
            body = (f"{len(part):,} purchases ({len(part) / len(df):.0%})<br>"
                    f"Avg. probability {part['prob_return'].mean():.0%} · avg. spend €{part['spend_if_returns'].mean():,.0f}"
                    if len(part) else "No purchases in this view")
            st.markdown(f'<div class="mini" style="border-left-color:{color}"><b>{name}</b><br>'
                        f'<span>{desc}</span><br>{body}</div>', unsafe_allow_html=True)
        st.download_button("Download this view (CSV)", df.to_csv(index=False).encode("utf-8"), "clusters.csv",
                           "text/csv", width="stretch")

    section("Final models")
    m = st.columns(2, gap="large")
    m[0].markdown(card("Classification", "Oblique Random Forest",
                       f"Test: ROC AUC 0.812 · F1 0.787 · threshold {thr:.2f}"), unsafe_allow_html=True)
    m[1].markdown(card("Regression", "XGBoost + RFE",
                       "Test: RMSE €2,204 · MAE €1,160 · R² 0.514"), unsafe_allow_html=True)


# ----------------------------------------------------------------------------- page 3: Errors
def read_csv(path: str):
    return pd.read_csv(path) if Path(path).exists() else None


def reliability_chart(df: pd.DataFrame, title: str, axis_title: str, fmt, domain=None, ref=None, ref_label=""):
    df = df.copy()
    df["label"] = df["metric"].map(fmt)
    base = alt.Chart(df).encode(x=alt.X("customer_type:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)))
    bars = base.mark_bar(size=70).encode(
        y=alt.Y("metric:Q", title=axis_title, scale=alt.Scale(domain=domain) if domain else alt.Undefined),
        color=alt.Color("customer_type:N", scale=alt.Scale(domain=["First Purchase", "Returning Customer"],
                                                           range=[ORANGE, DARK]), legend=None),
        tooltip=[alt.Tooltip("customer_type:N", title="Customer type"), alt.Tooltip("n:Q", title="Purchases"),
                 alt.Tooltip("label:N", title=axis_title)])
    layers = [bars, base.mark_text(dy=-9, fontWeight="bold", fontSize=14).encode(y="metric:Q", text="label:N")]
    if ref is not None:
        layers.append(alt.Chart(pd.DataFrame({"r": [ref]})).mark_rule(color="#888", strokeDash=[5, 4]).encode(y="r:Q"))
        layers.append(alt.Chart(pd.DataFrame({"r": [ref], "t": [ref_label]})).mark_text(
            align="left", dx=4, dy=-6, color="#666", fontSize=11).encode(y="r:Q", text="t:N", x=alt.value(2)))
    return alt.layer(*layers).properties(title=alt.TitleParams(title, anchor="start", fontSize=15), height=260)


def render_errors():
    section("Errors")
    st.caption("Where are the models less reliable? Out-of-fold results on the development set, by customer type.")
    cls = read_csv("results/open_ended/classification_reliability.csv")
    reg = read_csv("results/open_ended/regression_reliability.csv")
    if cls is None and reg is None:
        st.info("No results yet. Run `python open_ended.py --run RUN_ID` (the id is the timestamp in "
                "`results/run_classification_<id>.txt`), then reload this page.")
        return
    c1, c2 = st.columns(2, gap="large")
    if cls is not None:
        c1.altair_chart(reliability_chart(cls, "Classification: ROC AUC", "ROC AUC", lambda v: f"{v:.2f}",
                                          domain=[0, 1], ref=0.5, ref_label="random guess"), width="stretch")
        table = cls.rename(columns={"customer_type": "Customer type", "n": "Purchases", "metric": "ROC AUC",
                                    "recall": "Recall", "FPR": "False positive rate"})
        c1.dataframe(table.round(2), hide_index=True, width="stretch")
        if len(cls) == 2:
            first, ret = cls.iloc[0], cls.iloc[1]
            c1.caption(f"{first['customer_type']}s are harder to predict (AUC {first['metric']:.2f}) than "
                       f"{ret['customer_type'].lower()}s (AUC {ret['metric']:.2f}): there is no purchase history to learn from.")
    if reg is not None:
        c2.altair_chart(reliability_chart(reg, "Regression: RMSE", "RMSE (€)", lambda v: f"€{v:,.0f}"), width="stretch")
        table = reg.rename(columns={"customer_type": "Customer type", "n": "Purchases", "metric": "RMSE (€)",
                                    "MAE": "MAE (€)", "mean_spend": "Mean spend (€)"})
        c2.dataframe(table.round(0), hide_index=True, width="stretch")
        if len(reg) == 2 and "mean_spend" in reg.columns:
            first, ret = reg.iloc[0], reg.iloc[1]
            c2.caption(f"Typical error (RMSE) against the mean spend: {first['metric'] / first['mean_spend']:.1f}× for "
                       f"{first['customer_type'].lower()}s, {ret['metric'] / ret['mean_spend']:.1f}× for "
                       f"{ret['customer_type'].lower()}s.")


# ----------------------------------------------------------------------------- page 4: Explainability
PLOT_ORDER = ["shap_beeswarm", "shap_bar", "permutation_importance", "rankings"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def plot_sort_key(path: Path):
    stem = path.stem.lower()
    for i, name in enumerate(PLOT_ORDER):
        if stem.startswith(name):
            return i, stem
    return len(PLOT_ORDER), stem


def show_images(paths: list, ncols: int = 2):
    cols = st.columns(ncols)
    for i, path in enumerate(paths):
        cols[i % ncols].image(str(path), caption=path.stem.replace("_", " "), width="stretch")


def render_explain(ctx: dict):
    section("Explainability")
    st.caption("Which features matter most across all customers, and examples of single customers "
               "(made by main.py / src.explanation).")
    shap_dir = Path((ctx["config"].get("explain") or {}).get("output_dir", "results/shap"))
    if not shap_dir.exists():
        st.info(f"No plots in {shap_dir}/ yet. Run `python main.py` with explain.enabled: true, "
                f"or `python -m src.explanation`.")
        return
    tasks = [("Classification: will they return?", "classification"), ("Regression: how much will they spend?", "regression")]
    for tab, (_, folder) in zip(st.tabs([t[0] for t in tasks]), tasks):
        with tab:
            task_dir = shap_dir / folder
            global_imgs = sorted((p for p in task_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS),
                                 key=plot_sort_key) if task_dir.exists() else []
            local_imgs = sorted(p for p in (task_dir / "local").rglob("*")
                                if p.suffix.lower() in IMAGE_EXTENSIONS) if (task_dir / "local").exists() else []
            if not global_imgs and not local_imgs:
                st.info(f"No plots in {task_dir}/ yet.")
                continue
            show_images(global_imgs)
            if local_imgs:
                with st.expander(f"Individual customers ({len(local_imgs)} plots)"):
                    show_images(local_imgs)


# ----------------------------------------------------------------------------- app
ctx = load_everything()
if "error" in ctx:
    st.error(ctx["error"])
    st.stop()

st.markdown('<div class="hero-title">Everything &amp; Then Some</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Will They Return, and How Much Will They Spend?</div>'
            '<div class="hero-band">Group 23 · ETAI 2026/27<br>'
            '<span style="font-weight:400;font-size:0.8rem">Ariana Louro (20231683) · Marta Romão (20231834) · '
            'Matheus Burani (20231600 / 20260577)</span></div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Client Interface", "Commercial Overview", "Errors", "Explainability"])
with tab1:
    render_client(ctx)
with tab2:
    render_business(ctx)
with tab3:
    render_errors()
with tab4:
    render_explain(ctx)
