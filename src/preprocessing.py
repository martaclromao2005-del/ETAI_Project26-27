"""
Preprocessing -- raw purchases in, model-ready data out: column renaming, invalid-value and structural-gap
handling, category cleanup, fixed-formula features, the feature/target split, a leak-safe
imputer/winsorizer/encoder/scaler recipe, and the chronological split that locks the final test set.

Three kinds of step, and where each one may run:
  - Stateless rules (clean_dataset, add_engineered_features, add_missingness_indicators, split_features_target):
    learn nothing from the data, never drop a row -> safe on train AND on the Kaggle test file.
  - Training-data decisions (drop_empty_rows, drop_duplicate_rows): remove rows -> labelled training file only.
    The Kaggle test file needs one prediction per row, so nothing is ever removed from it.
  - Fitted steps (imputation, winsorizing, encoding, scaling): live in `build_preprocessor`'s ColumnTransformer,
    inside the model Pipeline, so they are re-fitted on the training part of every CV fold only.

The same functions serve both tasks (classification and regression); only `build_preprocessor(task=...)`
differs, because the target encoder needs to know whether the target is binary or continuous.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)

from src.data import merge_clients


def rename_columns(df: pd.DataFrame, column_mapping: dict) -> pd.DataFrame:
    """Portuguese / mixed-style column names -> consistent English names (The new names are in config.yaml)."""
    return df.rename(columns=column_mapping)


def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Applies {column: {"min": ..., "max": ...}} domain rules (either bound optional) and sets violations to NaN,
    **in place** on `df`. Returns a small report: violations per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)


def apply_ordering_rules(df: pd.DataFrame, rules: list) -> pd.DataFrame:
    """
    Logical rules "smaller <= larger" (e.g. spend over 180 days cannot exceed spend over 365 days). When one is
    broken, the column named in `set_nan` is the wrong one and becomes NaN, **in place**. Returns a report.
    """
    report_rows = []
    for rule in rules:
        small, large, wrong = rule["smaller"], rule["larger"], rule["set_nan"]
        if small not in df.columns or large not in df.columns:
            continue
        violations = df[small].notna() & df[large].notna() & (df[small] > df[large])
        report_rows.append({"rule": f"{small} <= {large}", "set_nan": wrong, "violations": int(violations.sum())})
        df.loc[violations, wrong] = np.nan
    return pd.DataFrame(report_rows)


def extract_category_codes(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    "Maybe Tomorrow Payment 7" -> "7", "Region RG37: We Will See Later" -> "37". The surrounding text is the same
    for every category of a column, so only the first run of digits is kept. NaN stays NaN (`.str.extract` never
    turns a missing value into the text "nan").
    """
    out = df.copy()
    for col in columns:
        if col in out.columns:
            codes = out[col].astype("string").str.extract(r"(\d+)", expand=False)
            out[col] = codes.astype(object).where(codes.notna(), np.nan)        # pd.NA -> np.nan: sklearn imputers need it
    return out


def recompute_missing(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Missing but derivable: column = numerator / denominator, only where the column is NaN and denominator > 0."""
    out = df.copy()
    for col, parts in rules.items():
        num, den = parts["numerator"], parts["denominator"]
        if {col, num, den} <= set(out.columns):
            can_fill = out[col].isna() & (out[den] > 0) & out[num].notna()
            out.loc[can_fill, col] = out.loc[can_fill, num] / out.loc[can_fill, den]
    return out


def fill_structural_gaps(df: pd.DataFrame, rules: dict, count_column: str = "prior_purchase_count") -> pd.DataFrame:
    """
    History summaries that do not exist yet are not "missing at random": the mean of zero purchases, or the std of
    one purchase, simply is not defined. `rules` is {column: max_prior_purchases}: where
    `prior_purchase_count <= max_prior_purchases` and the value is NaN, it becomes 0.
    """
    out = df.copy()
    for col, max_prior in rules.items():
        if col in out.columns and count_column in out.columns:
            structural = out[col].isna() & (out[count_column] <= max_prior)
            out.loc[structural, col] = 0.0
    return out


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict, date_column: str) -> pd.DataFrame:
    """
    Applies the cleaning rules in `diagnostics_config`, in this order: parse the date, extract category codes,
    impossible values -> NaN, broken logical rules -> NaN, recompute what is derivable, fill structural gaps, drop
    redundant columns. Target-agnostic and row-preserving (same rows, same order), so it runs unchanged on the
    Kaggle test file.
    """
    out = df.copy()
    out[date_column] = pd.to_datetime(out[date_column], errors="coerce")          # ISO yyyy-mm-dd in the files
    out = extract_category_codes(out, diagnostics_config.get("category_code_columns", []))

    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))
    apply_ordering_rules(out, diagnostics_config.get("ordering_rules", []))
    out = recompute_missing(out, diagnostics_config.get("recompute", {}))
    out = fill_structural_gaps(out, diagnostics_config.get("structural_zero_fill", {}))

    drop = [c for c in diagnostics_config.get("redundant_columns", []) if c in out.columns]
    return out.drop(columns=drop)


# --------------------------------------------------------------------------------------------------
# 2. Training-data decisions: these REMOVE rows -> labelled training file only
# --------------------------------------------------------------------------------------------------
def drop_empty_rows(df: pd.DataFrame, max_missing_share: float, ignore_columns: list) -> pd.DataFrame:
    """
    TRAINING DATA ONLY. Drops rows where at least `max_missing_share` of the predictor columns are missing
    (`ignore_columns` -- targets, ids -- are not counted). In train these 65 rows hold nothing but the targets.
    """
    predictors = [c for c in df.columns if c not in set(ignore_columns)]
    missing_share = df[predictors].isna().mean(axis=1)
    return df.loc[missing_share < max_missing_share]


def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """TRAINING DATA ONLY. Drops exact duplicate rows and repeated ids (keeping the first). None found in this data."""
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out


# --------------------------------------------------------------------------------------------------
# 3. Fixed-formula features: stateless
# --------------------------------------------------------------------------------------------------
def _safe_ratio(numerator: pd.Series, denominator: pd.Series, eps: float) -> pd.Series:
    """numerator / denominator, NaN (never inf) where the denominator is ~0 or missing."""
    return numerator / denominator.where(denominator.abs() > eps)


def add_engineered_features(df: pd.DataFrame, features_config: dict) -> pd.DataFrame:
    """
    Returns a copy of `df` with the extra columns below. Each value is a fixed formula on the SAME row, so nothing is
    learned from the data (no mean, no quantile, no target) and everything is known at purchase time.

    Date parts            purchase_month, purchase_dayofweek (no year: test dates are later than any training date)
    Customer              customer_age_years = purchase year - customer_since_year; is_first_purchase
    Current basket        discount_rate, margin_rate, tax_rate, spend_per_detail, has_shipping, has_discount
    Rhythm                overdue_ratio (days since last purchase / usual gap: > 1 = "late"), purchases_per_year
    Momentum              spend_ratio_90_365, count_ratio_90_365 (recent share of the last year's activity)
    Basket vs. habit      current_vs_prior_mean (this invoice / the customer's usual one)
    """
    eps = features_config.get("min_denominator", 1e-9)
    out = df.copy()
    date = out["purchase_date"]

    parts = features_config.get("date_parts", [])
    if "month" in parts:
        out["purchase_month"] = date.dt.month
    if "dayofweek" in parts:
        out["purchase_dayofweek"] = date.dt.dayofweek
    out["customer_age_years"] = date.dt.year - out["customer_since_year"]

    out["is_first_purchase"] = (out["prior_purchase_count"] == 0).astype(int)      # NaN count -> 0
    out["has_shipping"] = (out["shipping_cost"] > 0).astype(int)
    discounts = out["line_discount"] + out["global_discount"]
    out["has_discount"] = (discounts > 0).astype(int)

    out["discount_rate"] = _safe_ratio(discounts, out["gross_total"], eps)
    out["margin_rate"] = _safe_ratio(out["net_total"] - out["cost"], out["net_total"], eps)
    out["tax_rate"] = _safe_ratio(out["total_tax"], out["net_total"], eps)
    out["spend_per_detail"] = _safe_ratio(out["total_amount_due"], out["detail_count"], eps)

    out["overdue_ratio"] = _safe_ratio(out["days_since_previous_purchase"], out["prior_mean_gap_days"], eps)
    out["purchases_per_year"] = _safe_ratio(out["prior_purchase_count"], out["customer_tenure_days"] / 365.0, eps)
    out["spend_ratio_90_365"] = _safe_ratio(out["spend_90d"], out["spend_365d"], eps)
    out["count_ratio_90_365"] = _safe_ratio(out["purchase_count_90d"], out["purchase_count_365d"], eps)
    out["current_vs_prior_mean"] = _safe_ratio(out["total_amount_due"], out["prior_mean_purchase_value"], eps)
    return out


def add_missingness_indicators(df: pd.DataFrame, indicator_sources: list) -> pd.DataFrame:
    """
    Adds a `<col>_was_missing` flag for each listed column, BEFORE it gets imputed, so a model can still see the gap
    even though the fill value (median / "missing") cannot carry it. Target-agnostic.
    """
    out = df.copy()
    for col in indicator_sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


# --------------------------------------------------------------------------------------------------
# 4. Features / targets / locked test set
# --------------------------------------------------------------------------------------------------
def prepare_dataset(df_raw: pd.DataFrame, clients: pd.DataFrame, config: dict, training: bool) -> pd.DataFrame:
    """
    Raw purchases -> cleaned table with engineered features and missing-value flags, in the order main.py runs it.
    `training=True` (labelled train file only) also drops the empty rows and duplicates; with `training=False`
    every input row comes out, in the same order.
    """
    data_cfg, diag_cfg = config["data"], config["diagnostics"]
    df = rename_columns(df_raw, data_cfg["column_mapping"])
    if training:
        ignore = [data_cfg["target_clf"], data_cfg["target_reg"], data_cfg["id_column"], data_cfg["customer_column"]]
        df = drop_empty_rows(df, diag_cfg["max_missing_row_share"], ignore)
        df = drop_duplicate_rows(df, data_cfg["id_column"])
    df = merge_clients(df, clients, data_cfg["customer_column"], diag_cfg.get("redundant_client_columns"))
    df = clean_dataset(df, diag_cfg, data_cfg["date_column"])
    df = add_engineered_features(df, config["features"])
    return add_missingness_indicators(df, config["preprocessing"]["missing_indicator_sources"])


def split_features_target(df: pd.DataFrame, data_config: dict):
    """
    Returns (X, y, extras).
      - X: every column except the targets and the keys. The preprocessor picks the ones it uses by name.
      - y: DataFrame with both targets (classification + regression), or None on label-free data.
      - extras: id, customer id and purchase date -- kept aside for traceability, the chronological split and
        group analysis, never as features.
    """
    targets = [data_config["target_clf"], data_config["target_reg"]]
    keys = [data_config["id_column"], data_config["customer_column"], data_config["date_column"]]
    y = df[targets].copy() if targets[0] in df.columns else None
    extras = df[keys].copy()
    drop = set(targets) | set(data_config.get("drop_columns", [])) | set(keys)
    X = df[[c for c in df.columns if c not in drop]]
    return X, y, extras


def regression_mask(y: pd.DataFrame, data_config: dict) -> pd.Series:
    """
    Rows the regression model learns from: customers who returned AND whose spend is known. The 196 train rows
    flagged as returning but with no recorded spend stay in the classification task, but have no regression target.
    """
    return (y[data_config["target_clf"]] == 1) & y[data_config["target_reg"]].notna()


def split_dev_test(X, y, extras, date_column: str, test_size: float, embargo_days: int):
    """
    Sets the final test set aside CHRONOLOGICALLY, mimicking Kaggle (test = later purchases than train):
      - locked test set: the most recent `test_size` share of the rows. Never used to fit, tune, compare or choose.
      - embargo: development rows closer than `embargo_days` to the start of the test period are dropped, because
        their 90-day target window would reach into it.
      - development set: everything earlier. Returned sorted by date, which is what a time-series CV needs.
    Returns X_dev, X_test, y_dev, y_test, extras_dev, extras_test.
    """
    order = extras[date_column].sort_values(kind="stable").index
    if extras[date_column].isna().any():
        raise ValueError("Rows without a purchase date cannot be placed in time: drop them before the split.")
    n_test = int(np.ceil(test_size * len(order)))
    test_start = extras.loc[order[-n_test], date_column]
    is_test = extras[date_column] >= test_start
    is_dev = extras[date_column] <= test_start - pd.Timedelta(days=embargo_days)
    dev_idx, test_idx = order[is_dev.loc[order].values], order[is_test.loc[order].values]

    def take(obj, idx):
        return None if obj is None else obj.loc[idx]
    return (take(X, dev_idx), take(X, test_idx), take(y, dev_idx), take(y, test_idx),
            take(extras, dev_idx), take(extras, test_idx))


def check_feature_columns(X: pd.DataFrame, preprocessing_config: dict) -> None:
    """Fails early, with the names, if a column listed in config.yaml's `preprocessing` section is not in X."""
    wanted = [c for key in ["numeric_features", "log_features", "categorical_features", "binary_features"]
              for c in preprocessing_config.get(key, [])]
    wanted += [f"{c}_was_missing" for c in preprocessing_config.get("missing_indicator_sources", [])]
    missing = [c for c in wanted if c not in X.columns]
    if missing:
        raise KeyError(f"Columns listed in config.yaml but not in the data: {missing}")


# --------------------------------------------------------------------------------------------------
# 5. The leak-safe recipe (everything here is FITTED, so it lives inside the model Pipeline)
# --------------------------------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """
    Caps each column at the lower/upper quantiles learned in `fit`. The EDA found that the extreme tails are real
    high-value customers, not errors, so they are capped rather than removed. The caps come from the TRAINING rows
    only; validation / test / new rows are clipped to those same limits.
    """

    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.lower_quantile, axis=0)
        self.upper_ = np.nanquantile(X, self.upper_quantile, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


def _log1p_nonneg(X):
    """log(1 + x) for x >= 0 (negatives, impossible here, are clipped to 0). Module-level so the model can be saved."""
    return np.log1p(np.clip(X, 0, None))


def _count_encoder(seed):
    from category_encoders import CountEncoder          # imported only if chosen: keeps the other options dependency-free
    return CountEncoder(handle_unknown=0, handle_missing=0)


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

# Target encoding uses sklearn's TargetEncoder, which cross-fits: each training row is encoded with category means
# computed on the OTHER internal folds, never with its own label. Categories unseen at predict time (e.g. commercial
# zone 1 and warehouse 2 only appear in the test period) get the overall target mean.
_ENCODERS = {
    "onehot": lambda seed, task: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed, task: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed, task: _count_encoder(seed),
    "target": lambda seed, task: (
        TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed))
        if task == "classification"
        else TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=seed))),
}


def build_preprocessor(preprocessing_config: dict, task: str = "classification") -> ColumnTransformer:
    """
    Factory: the unfitted, leak-safe ColumnTransformer described by config.yaml's `preprocessing` section.

      numeric       impute -> [winsorize] -> scale
      log_features  impute -> [winsorize] -> log1p -> scale        (right-skewed money / count columns)
      categorical   impute ("missing" is a category) -> encode
      binary + was_missing flags   passed through untouched

    `task` ("classification" | "regression") only matters for the target encoder. Nothing is fitted here: that
    happens later, on the training part of each CV fold, because this object sits inside the model's Pipeline.
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'")
    cfg = preprocessing_config
    imputation = cfg.get("imputation", {})
    scaler_factory = _SCALERS[cfg["scaler"]]
    seed = cfg.get("random_state")

    def scaler():
        return scaler_factory() if callable(scaler_factory) else scaler_factory

    def winsor_step():
        out = cfg.get("outliers", {})
        if out.get("method", "none") == "winsorize":
            return [("winsorize", Winsorizer(out.get("lower_quantile", 0.01), out.get("upper_quantile", 0.99)))]
        return []

    numeric_pipeline = Pipeline(
        [("impute", SimpleImputer(strategy=imputation.get("numeric_strategy", "median")))]
        + winsor_step() + [("scale", scaler())])
    log_pipeline = Pipeline(
        [("impute", SimpleImputer(strategy=imputation.get("numeric_strategy", "median")))]
        + winsor_step()
        + [("log", FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one")), ("scale", scaler())])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"),
                                 fill_value=imputation.get("categorical_fill_value", "missing"))),
        ("encode", _ENCODERS[cfg["encoder"]](seed, task)),
    ])
    indicator_cols = [f"{c}_was_missing" for c in cfg.get("missing_indicator_sources", [])]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, cfg["numeric_features"]),
        ("log", log_pipeline, cfg["log_features"]),
        ("categorical", categorical_pipeline, cfg["categorical_features"]),
        ("flags", "passthrough", cfg.get("binary_features", []) + indicator_cols),
    ])