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
    Applies {column: {"min": ..., "max": ...}} domain rules (either lower or upper bound optional) and sets violations 
    to NaN, in place on `df`. Returns a small report: violations per column.
    
    Example rules:  {"days_since_previous_purchase": {"min": 0}}
    Bounds are inclusive: a value equal to the min or max is valid.
    """
    report_rows = [] # create a dictionary for each column
    for column, bounds in rules.items(): # Columns not in the DataFrame are ignored
        if column not in df.columns:
            continue

        # Anything that is not a number becomes NaN.
        numeric = pd.to_numeric(df[column], errors="coerce")

        # Return True/False Series for each bound, or True for all rows if the bound is not specified.
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)

        # A violation is a real value (not already missing) that fails at least one bound.
        # `notna()` matters: comparisons with NaN are False, so without it existing NaNs would count as violations
        violations = numeric.notna() & ~(lower_ok & upper_ok)
       
        # Record how many rows broke this rule, for the report
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})

        # Overwrite the impossible values with NaN directly in `df` (this is the "in place" part).
        # From here on they are ordinary missing values and the imputer will deal with them.
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)

def apply_ordering_rules(df: pd.DataFrame, rules: list) -> pd.DataFrame:
    """
    Logical rules "smaller <= larger" (e.g. spend over 180 days cannot exceed spend over 365 days). When one is
    broken, the column named in `set_nan` is the wrong one and becomes NaN. Returns a report.

    Example rule (from config.yaml):
        {smaller: "spend_180d", larger: "spend_365d", set_nan: "spend_365d"}
    Equal values are fine: only "smaller > larger" counts as a violation.
    """
    report_rows = []
    for rule in rules:
        small, large, wrong = rule["smaller"], rule["larger"], rule["set_nan"]
    
        if small not in df.columns or large not in df.columns:
            continue

        violations = df[small].notna() & df[large].notna() & (df[small] > df[large])

        # Record how many rows broke this rule, for the report
        report_rows.append({"rule": f"{small} <= {large}", "set_nan": wrong, "violations": int(violations.sum())})

        # Overwrite the untrusted value with NaN directly in `df`.
        df.loc[violations, wrong] = np.nan

    return pd.DataFrame(report_rows)


#### VER ESTA FUNCÃO, VER SE EXTRAI O NOMES CORRECTAMENTE 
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
        if {col, num, den} <= set(out.columns): #`<=` means "is a subset of" the existing columns.
            # To fill a row, all three conditions must hold:
            #   1. the value is missing (never overwrite a value that exists)
            #   2. the denominator is above 0 (avoids dividing by zero: a customer with 0 prior purchases has no mean)
            #   3. the numerator exists (otherwise the result would be NaN anyway)
            can_fill = out[col].isna() & (out[den] > 0) & out[num].notna()
            out.loc[can_fill, col] = out.loc[can_fill, num] / out.loc[can_fill, den]
    return out

def fill_structural_gaps(df: pd.DataFrame, rules: dict, count_column: str = "prior_purchase_count") -> pd.DataFrame:
    """
    History summaries that do not exist yet are not "missing at random": the mean of zero purchases, or the std of
    one purchase, simply is not defined. 
    
    `rules` is {column: max_prior_purchases}: where `prior_purchase_count <= max_prior_purchases` and the value is NaN, 
    it becomes 0.
    """
    out = df.copy()  # work on a copy: the original df is left untouched

    for col, max_prior in rules.items():
        # col        -> the history column to fill (e.g. prior_std_gap_days)
        # max_prior  -> up to how many prior purchases the statistic is undefined (from config.yaml)

        if col in out.columns and count_column in out.columns:

            # A gap is "structural" when BOTH hold:
            #   1. the value is missing, and
            #   2. the customer has so few prior purchases that the statistic could not be calculated.
            # A missing value for a customer with many purchases does NOT match: that is a real gap,
            # and it is left for the Pipeline's imputer.
            structural = out[col].isna() & (out[count_column] <= max_prior)

            # Fill those rows with 0. Values that already exist are never overwritten.
            out.loc[structural, col] = 0.0


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict, date_column: str) -> pd.DataFrame:
    """
    Applies the cleaning rules in `diagnostics_config`, in this order: 
    1. parse the date, extract category codes,
    2. impossible values -> NaN, broken logical rules -> NaN,
    3. recompute what is derivable,
    4. fill structural gaps,
    5. drop redundant columns.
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


def safe_ratio(numerator: pd.Series, denominator: pd.Series, eps: float) -> pd.Series:
    """ Divides numerator by denominator, row by row, but returns NaN where the 
    denominator is missing or close to 0 (<= eps), which dividing will give a result close to infinity). """
    return numerator / denominator.where(denominator.abs() > eps)

###### VER ESTA MERDA CLAUDE QUE FEZ ESTAS ########################################################################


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
    # Threshold below which a denominator counts as zero (see safe_ratio)
    eps = features_config.get("min_denominator", 1e-9)
    out = df.copy()
    date = out["purchase_date"]

    # ---Date parts---
    # seasonality (month, weekday). No year: test dates are later than any in train,
    # and month/weekday repeat every year, so they carry over to unseen periods while a year would not. 
    parts = features_config.get("date_parts", [])  # which parts to build is chosen in config.yaml
    if "month" in parts:
        out["purchase_month"] = date.dt.month           # Pandas attribute that returns 1-12
    if "dayofweek" in parts:
        out["purchase_dayofweek"] = date.dt.dayofweek   # Pandas attribute that returns 0 = Monday ... 6 = Sunday

    # --- Customer ---
    # How many years the customer had been registered when they bought (customer_since_year comes from clientes.csv)
    out["customer_age_years"] = date.dt.year - out["customer_since_year"]

    # 1 if there is no purchase history, else 0. A missing count compares as False, so it becomes 0.
    out["is_first_purchase"] = (out["prior_purchase_count"] == 0).astype(int)

    # --- Current basket: yes/no flags whether the invoice has shipping or any discoun ---
    out["has_shipping"] = (out["shipping_cost"] > 0).astype(int)
    discounts = out["line_discount"] + out["global_discount"]   # total discount = per-line + global
    out["has_discount"] = (discounts > 0).astype(int)

    # --- Current basket: rates. Dividing by a size makes invoices of different sizes comparable.
    # `safe_ratio` returns NaN instead of inf when the denominator is ~0 (the imputer fills it later). ---
    out["discount_rate"] = safe_ratio(discounts, out["gross_total"], eps)                      # share of the gross taken off
    out["margin_rate"] = safe_ratio(out["net_total"] - out["cost"], out["net_total"], eps)     # (net - cost) / net
    out["tax_rate"] = safe_ratio(out["total_tax"], out["net_total"], eps)                      # tax as a share of net
    out["spend_per_detail"] = safe_ratio(out["total_amount_due"], out["detail_count"], eps)    # average value per line


    # --- Rhythm: is this customer buying earlier or later than usual? ---
    # > 1 means more days have passed than their usual gap between purchases ("late")
    out["overdue_ratio"] = safe_ratio(out["days_since_previous_purchase"], out["prior_mean_gap_days"], eps)
    # Purchases per year of being a customer (tenure is in days, so divide by 365 to get years)
    out["purchases_per_year"] = safe_ratio(out["prior_purchase_count"], out["customer_tenure_days"] / 365.0, eps)

    # --- Momentum: how much of the last year's activity happened in the last 90 days? ---
    out["spend_ratio_90_365"] = safe_ratio(out["spend_90d"], out["spend_365d"], eps)
    out["count_ratio_90_365"] = safe_ratio(out["purchase_count_90d"], out["purchase_count_365d"], eps)

    # --- Basket vs. habit: > 1 means this invoice is bigger than the customer's usual one ---
    out["current_vs_prior_mean"] = safe_ratio(out["total_amount_due"], out["prior_mean_purchase_value"], eps)
    return out


###########################################################################################


#### VER SE FAZ SENTIDO
def add_missingness_indicators(df: pd.DataFrame, indicator_sources: list) -> pd.DataFrame:
    """
    For each listed column, adds a new column `<col>_was_missing`: 1 if the value was empty in that row, 0 if not.
    This flag keeps the information "this value was empty", so the model can still use it.
    This must run before imputation: afterwards the gap is filled and can no longer be detected.
    """
    out = df.copy()
    for col in indicator_sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out

###########################################################################################


def prepare_dataset(df_raw: pd.DataFrame, clients: pd.DataFrame, config: dict, training: bool) -> pd.DataFrame:
    """
    Raw purchases -> cleaned table with engineered features and missing-value flags, in the order main.py runs it.
    `training=True` (labelled train file only) also drops the empty rows and duplicates; with `training=False`
    every input row comes out, in the same order.
    """
    # Pull out the two config sections used below, to keep the lines short
    data_cfg, diag_cfg = config["data"], config["diagnostics"]

    # rename the columns to consistent English (mapping is in config.yaml)
    df = rename_columns(df_raw, data_cfg["column_mapping"])

    # remove rows. Only allowed on the training set.
    if training:
        # Columns that are NOT counted when deciding whether a row is "empty": the targets and the keys.
        ignore = [data_cfg["target_clf"], data_cfg["target_reg"], data_cfg["id_column"], data_cfg["customer_column"]]

        # Drop rows where at least 70% of the remaining columns are missing
        df = drop_empty_rows(df, diag_cfg["max_missing_row_share"], ignore)

        # Drop exact duplicate rows and repeated IDs (none were found in this data)
        df = drop_duplicate_rows(df, data_cfg["id_column"])


##### VER ESTA PARTE DO MARGE ######################33

    # add the customer columns from clientes.csv. This comes after the empty-row check on purpose:
    # the client columns would be filled for those rows and dilute their share of missing values.
    # The merge never changes the number of rows (it raises an error if it would).
    df = merge_clients(df, clients, data_cfg["customer_column"], diag_cfg.get("redundant_client_columns"))

    # apply the cleaning rules (dates, category codes, invalid values, logical rules, structural gaps).
    df = clean_dataset(df, diag_cfg, data_cfg["date_column"])

    # Step 5: add the engineered features (ratios, flags, date parts). Needs the cleaned columns, so it comes after step 4.
    df = add_engineered_features(df, config["features"])

    # Step 6: add the `_was_missing` flags.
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