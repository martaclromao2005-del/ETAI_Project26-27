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
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (makes IterativeImputer importable)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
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

def apply_ordering_rules(df: pd.DataFrame, rules: list, tolerance: float = 0.01) -> pd.DataFrame:
    """
    Logical rules "smaller <= larger" (e.g. spend over 180 days cannot exceed spend over 365 days). When one is
    broken, the column named in `set_nan` is the wrong one and becomes NaN. Returns a report.

    Example rule (from config.yaml):
        {smaller: "spend_180d", larger: "spend_365d", set_nan: "spend_365d"}
    Equal values are fine: only "smaller > larger" by more than `tolerance` (1 cent) counts as a violation. Without it,
    two equal amounts that differ only by decimal rounding (0.00000000000001) would be flagged as errors.
    """
    report_rows = []
    for rule in rules:
        small, large, wrong = rule["smaller"], rule["larger"], rule["set_nan"]
    
        if small not in df.columns or large not in df.columns:
            continue

        violations = df[small].notna() & df[large].notna() & (df[small] > df[large] + tolerance)

        # Record how many rows broke this rule, for the report
        report_rows.append({"rule": f"{small} <= {large}", "set_nan": wrong, "violations": int(violations.sum())})

        # Overwrite the untrusted value with NaN directly in `df`.
        df.loc[violations, wrong] = np.nan

    return pd.DataFrame(report_rows)

def canonicalize_categories(df: pd.DataFrame, columns_and_maps: dict) -> pd.DataFrame:
    """Replaces each label by its code using the {column: {label: code}} mapping from config.yaml."""
    out = df.copy()
    for col, mapping in columns_and_maps.items():
        if col in out.columns:
            cleaned = out[col].astype("string").str.strip()          # remove stray spaces
            mapped = cleaned.str.lower().map(mapping)                # lookup is case-insensitive; unknown -> missing
            result = mapped.fillna(cleaned)                          # unknown labels keep their original text
            out[col] = result.astype(object).where(result.notna(), np.nan)   # pd.NA -> np.nan for sklearn
    return out


def extract_category_codes(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Keeps only the category code of each label: "Maybe Tomorrow Payment 7" -> "7",
    "Region RG37: We Will See Later" -> "37". The surrounding text is the same for every category of a column,
    so only the first run of digits is kept. NaN stays NaN (`.str.extract` never turns a missing value into
    the text "nan").

    Which columns it is applied to is set by `category_code_columns` in config.yaml.
    Columns with an explicit mapping in `canonical_categories`are handled by `canonicalize_categories`.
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

def repair_history_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fills missing recency / frequency values that can be calculated EXACTLY from the other history columns,
    instead of leaving them for the median imputer.

    For a customer with n prior purchases:
        customer_tenure_days           = days from the first purchase to today
        days_since_previous_purchase   = days from the last prior purchase to today
    so (tenure - days_since) is the time from the first to the last prior purchase, which holds n - 1 gaps:
        prior_mean_gap_days = (tenure - days_since) / (n - 1)
    (checked on train.csv: exact on every row where all four columns exist).

    Example: tenure 400, n = 5, days_since 40, mean gap missing -> (400 - 40) / 4 = 90 days.

    Runs after `flag_invalid_values`, so sentinels and negative values are already NaN and get repaired too.
    First purchases (n = 0) are not touched: there is nothing to calculate, `fill_structural_gaps` handles them.
    """
    out = df.copy()
    needed = ["prior_purchase_count", "customer_tenure_days", "prior_mean_gap_days", "days_since_previous_purchase"]
    if not set(needed) <= set(out.columns):
        return out

    n, tenure = out["prior_purchase_count"], out["customer_tenure_days"]
    gap, since = out["prior_mean_gap_days"], out["days_since_previous_purchase"]

    # 1. Mean gap missing, days_since known -> mean gap from the formula (needs at least 2 purchases: 1+ gap)
    need = gap.isna() & since.notna() & (n >= 2)
    out.loc[need, "prior_mean_gap_days"] = ((tenure - since) / (n - 1))[need]

    # 2. days_since missing, mean gap known -> the same formula solved for days_since
    need = since.isna() & gap.notna() & (n >= 2)
    out.loc[need, "days_since_previous_purchase"] = (tenure - gap * (n - 1))[need]

    # 3. Only one prior purchase: it is both the first and the last one, so days_since = tenure
    need = since.isna() & (n == 1)
    out.loc[need, "days_since_previous_purchase"] = tenure[need]

    # A repair must never create an impossible value: if an input was wrong and the result is negative,
    # it goes back to NaN and is left for the imputer.
    for col in ["prior_mean_gap_days", "days_since_previous_purchase"]:
        out.loc[out[col] < 0, col] = np.nan
    return out



def fill_structural_gaps(df: pd.DataFrame, rules: dict, count_column: str = "prior_purchase_count") -> pd.DataFrame:
    """
    History summaries that do not exist yet are not "missing at random": the mean of zero purchases, or the std of
    one purchase, simply is not defined. 
    
    `rules` is {column: max_prior_purchases}: where `prior_purchase_count <= max_prior_purchases` and the value is NaN, 
    it becomes 0.
    """
    out = df.copy() 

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

    return out


def convert_integer_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Counts that were loaded as float (the empty rows of the training file contain missing values) -> integer.
    Only done when the column has no missing value and every value is a whole number, so nothing is rounded or lost.
    """
    out = df.copy()
    for col in columns:
        if col in out.columns and out[col].notna().all() and (out[col] % 1 == 0).all():
            out[col] = out[col].astype("int64")
    return out


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict, date_column: str) -> pd.DataFrame:
    """
    Applies the cleaning rules in `diagnostics_config`, in this order: 
    1. parse the date, convert the count columns to integers, label -> code for the categorical columns,
    2. impossible values -> NaN, broken logical rules -> NaN,
    3. recompute what is derivable (means from totals, gaps / recency from tenure),
    4. fill structural gaps,
    5. drop redundant columns.
    """
    out = df.copy()
    out[date_column] = pd.to_datetime(out[date_column], errors="coerce")       
    out = convert_integer_columns(out, diagnostics_config.get("int_columns", []))
    out = canonicalize_categories(out, diagnostics_config.get("canonical_categories", {}))
    out = extract_category_codes(out, diagnostics_config.get("category_code_columns", []))

    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))
    apply_ordering_rules(out, diagnostics_config.get("ordering_rules", []))
    out = recompute_missing(out, diagnostics_config.get("recompute", {}))
    out = repair_history_gaps(out)                                              # exact fills from tenure / gaps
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

###### VER ESTA MERDA CLAUDE QUE FEZ ESTAS ########################################################################

def safe_ratio(numerator: pd.Series, denominator: pd.Series, eps: float) -> pd.Series:
    """ Divides numerator by denominator, row by row, but returns NaN where the 
    denominator is missing or close to 0 (<= eps), which dividing will give a result close to infinity). """
    return numerator / denominator.where(denominator.abs() > eps)


def add_engineered_features(df: pd.DataFrame, features_config: dict) -> pd.DataFrame:
    """
    Returns a copy of `df` with the extra columns below. Each value is a fixed formula on the SAME row, so nothing is
    learned from the data (no mean, no quantile, no target) and everything is known at purchase time.

    Date parts            purchase_month, purchase_dayofweek (no year: test dates are later than any training date)
    Customer              is_first_purchase (used only to split the performance report, not as a feature)
    Current basket        discount_rate, margin_rate, spend_per_detail, has_shipping, has_discount
    Rhythm                overdue_ratio (days since last purchase / usual gap: > 1 = "late"), purchases_per_year,
                          spend_per_year
    Recency / frequency   recency_score, purchase_rate: 0-1 scores, 0 = no history (see below)
    Momentum              spend_ratio_90_365, count_ratio_90_365 (recent share of the last year's activity)
    Basket vs. habit      current_vs_prior_mean (this invoice / the customer's usual one)

    Not every column here is a model feature: config.yaml (preprocessing.features.<task>) picks them. The ones left
    out are still built so the feature selection notebook can test them.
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
    out["spend_per_detail"] = safe_ratio(out["total_amount_due"], out["detail_count"], eps)    # average value per line


    # --- Rhythm: is this customer buying earlier or later than usual? ---
    # > 1 means more days have passed than their usual gap between purchases ("late")
    out["overdue_ratio"] = safe_ratio(out["days_since_previous_purchase"], out["prior_mean_gap_days"], eps)
    # Purchases per year of being a customer (tenure is in days, so divide by 365 to get years)
    out["purchases_per_year"] = safe_ratio(out["prior_purchase_count"], out["customer_tenure_days"] / 365.0, eps)
    # Past spend per year of being a customer. A first purchase has spent nothing before, so its rate is 0
    # (its tenure is 0, so the division alone would give NaN and the imputer would invent a value).
    out["spend_per_year"] = safe_ratio(out["prior_total_spend"], out["customer_tenure_days"] / 365.0, eps)
    out.loc[out["prior_purchase_count"] == 0, "spend_per_year"] = 0.0

    # --- Recency / frequency as scores from 0 to 1 (used instead of the raw day counts) ---
    # "Days since" has no value for a customer without history: it would be "infinitely long ago". Turned around,
    # infinitely long ago is simply 0, so no placeholder (median, 0 or 3650) is needed:
    #   score = scale / (scale + days)      scale = 90 (the target window): 0 days -> 1, 90 days -> 0.5, never -> 0
    # Examples: bought 30 days ago -> 0.75; 1 year ago -> 0.20; first purchase -> 0.
    # The values stay between 0 and 1, so linear models and distance-based steps are not distorted by huge values.
    scale = features_config.get("score_scale_days", 90)
    out["recency_score"] = scale / (scale + out["days_since_previous_purchase"])
    out.loc[out["prior_purchase_count"] == 0, "recency_score"] = 0.0            # never bought before
    out["purchase_rate"] = scale / (scale + out["prior_mean_gap_days"])
    out.loc[out["prior_purchase_count"] <= 1, "purchase_rate"] = 0.0            # no gap between purchases seen yet
    # A customer WITH history whose value was lost (and could not be repaired) keeps NaN: that is a real
    # missing value, and the Pipeline's imputer fills it.

    # --- Momentum: how much of the last year's activity happened in the last 90 days? ---
    out["spend_ratio_90_365"] = safe_ratio(out["spend_90d"], out["spend_365d"], eps)
    out["count_ratio_90_365"] = safe_ratio(out["purchase_count_90d"], out["purchase_count_365d"], eps)

    # --- Basket vs. habit: > 1 means this invoice is bigger than the customer's usual one ---
    out["current_vs_prior_mean"] = safe_ratio(out["total_amount_due"], out["prior_mean_purchase_value"], eps)
    return out


###########################################################################################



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

def prepare_dataset(df_raw: pd.DataFrame, clients: pd.DataFrame, config: dict, training: bool) -> pd.DataFrame:
    """
    Raw purchases -> cleaned table with engineered features and missing-value flags, in the order main.py runs it.
    `training=True` (labelled train file only) also drops the empty rows and duplicates; with `training=False`
    every input row comes out, in the same order.
    """

    data_cfg, diag_cfg = config["data"], config["diagnostics"]

    df = rename_columns(df_raw, data_cfg["column_mapping"])

    df = merge_clients(df, clients, data_cfg["customer_column"], diag_cfg.get("redundant_client_columns"))

    # remove rows. Only allowed on the training set
    if training:
        df = drop_empty_rows(df, diag_cfg["max_missing_row_share"], ignore_columns=[])
        df = drop_duplicate_rows(df, data_cfg["id_column"])

    df = clean_dataset(df, diag_cfg, data_cfg["date_column"])

    df = add_engineered_features(df, config["features"])

    return add_missingness_indicators(df, config["preprocessing"]["missing_indicator_sources"])

def split_features_target(df: pd.DataFrame, data_config: dict):
    """
    Returns (X, y, extras).
      - X: every column except the targets, the identifiers and the date. The preprocessor picks the ones it
        uses by name.
      - y: DataFrame with both targets (classification + regression), or None on label-free data.
      - extras: id, customer id and purchase date -- kept aside for traceability, the chronological split and
        group analysis, never as features.
    """
    # Names come from config.yaml
    targets = [data_config["target_clf"], data_config["target_reg"]]          # what we predict
    id_columns = [data_config["id_column"], data_config["customer_column"]]   # identify the row and the customer
    date_column = data_config["date_column"]                                  # orders rows in time (chronological split)

    # y: both targets in one table. The test file has no targets, so y is None there.
    # The check looks only at the first target: if it exists, the labels are present.
    y = df[targets].copy() if targets[0] in df.columns else None

    # extras: identifiers and date, kept aside for traceability, the chronological split and group analysis, never as features.
    extras = df[id_columns + [date_column]].copy()

    # Columns that must NOT reach the model: targets (would leak the answer), identifiers, the raw date,
    # and anything listed in drop_columns. A set merges the lists and removes duplicates.
    drop = set(targets) | set(data_config.get("drop_columns", [])) | set(id_columns) | {date_column}
    X = df[[c for c in df.columns if c not in drop]]
    return X, y, extras


def regression_mask(y: pd.DataFrame, data_config: dict) -> pd.Series:
    """
    Which rows can the regression model learn from?
    Only customers who bought again (repeat_purchase_90d = 1) AND have a recorded spend.

    Customers who did not return have no spend to learn from, so they are left out.
    196 training rows are marked as "returned" but have no spend value: they are still used by the
    classification model, but cannot be used here.
    Returns True for the rows to keep.
    """
    return (y[data_config["target_clf"]] == 1) & y[data_config["target_reg"]].notna()


def split_trainval_test(X, y, extras, date_column: str, test_size: float, buffer_days: int):
    """
    Sets the final test set aside CHRONOLOGICALLY (test = later purchases than train):
      - locked test set: the most recent `test_size` share of the rows. Never used to fit, tune, compare or choose.
      - buffer: trainval rows closer than `buffer_days` to the start of the test period are dropped, because
        their 90-day target window would reach into it.
      - trainval set: everything earlier, used to train and validate. Returned sorted by date, which is what a
        time-series CV needs.
    Returns X_trainval, X_test, y_trainval, y_test, extras_trainval, extras_test.
    """
    # A row without a date cannot be placed in time, so stop with a clear message instead of guessing
    if extras[date_column].isna().any():
        raise ValueError("Rows without a purchase date cannot be placed in time: drop them before the split.")

    # Row labels (the index) sorted from oldest to newest purchase.
    # kind="stable" keeps the original order among rows with the same date.
    order = extras[date_column].sort_values(kind="stable").index

    # How many rows go to the locked test set
    n_test = int(np.ceil(test_size * len(order)))

    # The test period starts at the date of the first row of that block (counting from the end of the sorted rows)
    test_start = extras.loc[order[-n_test], date_column]

    # Test = every row dated on or after the start. Rows that share the start date are all included,
    # so the test set can be slightly larger than n_test.
    is_test = extras[date_column] >= test_start

    # Trainval = rows dated at least `buffer_days` BEFORE the test start.
    # Rows in the gap between the two are in neither set: they are dropped (the buffer).
    is_trainval = extras[date_column] <= test_start - pd.Timedelta(days=buffer_days)

    # Turn the True/False masks into lists of row labels, in chronological order
    trainval_idx, test_idx = order[is_trainval.loc[order].values], order[is_test.loc[order].values]

    # Select the rows with the SAME labels in every table, so X, y and extras stay row-aligned
    X_trainval, X_test = X.loc[trainval_idx], X.loc[test_idx]
    extras_trainval, extras_test = extras.loc[trainval_idx], extras.loc[test_idx]

    # y is None when there are no labels, so it needs its own check
    y_trainval = y.loc[trainval_idx] if y is not None else None
    y_test = y.loc[test_idx] if y is not None else None

    return X_trainval, X_test, y_trainval, y_test, extras_trainval, extras_test


def task_preprocessing(preprocessing_config: dict, task: str) -> dict:
    """
    The preprocessing settings for one task: the shared settings (encoder, scaler, imputation, outliers, flags)
    plus that task's feature lists from `preprocessing.features.<task>` in config.yaml.
    The two tasks need different columns (feature selection notebook): regression, with ~3,300 rows and a very
    noisy target, does better with far fewer features than classification.
    Without a `features` block the shared lists are used, so older configs still work.
    """
    out = {key: value for key, value in preprocessing_config.items() if key != "features"}
    out.update((preprocessing_config.get("features") or {}).get(task, {}))
    return out


def check_feature_columns(X: pd.DataFrame, preprocessing_config: dict) -> None:
    """Fails early, with the names, if a column listed in config.yaml's `preprocessing` section is not in X."""
    wanted = [c for key in ["numeric_features", "log_features", "knn_features", "categorical_features", "binary_features"]
              for c in preprocessing_config.get(key, [])]
    wanted += [f"{c}_was_missing" for c in preprocessing_config.get("missing_indicator_sources", [])]
    missing = [c for c in wanted if c not in X.columns]
    if missing:
        raise KeyError(f"Columns listed in config.yaml but not in the data: {missing}")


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
    """log(1 + x) for x >= 0 (negatives, impossible here, are clipped to 0)."""
    return np.log1p(np.clip(X, 0, None))

class CountEncoder(BaseEstimator, TransformerMixin):
    """
    Replaces each category by how many TRAINING rows have it. A category never seen in training gets 0.
    Written here, with pandas, so no extra library is needed.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.counts_ = [X.iloc[:, j].value_counts() for j in range(X.shape[1])]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([X.iloc[:, j].map(self.counts_[j]).fillna(0).to_numpy(dtype=float)
                                for j in range(X.shape[1])])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)

_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

_ENCODERS = {
    "onehot": lambda seed, task: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed, task: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed, task: CountEncoder(),
    "target": lambda seed, task: (
        TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed))
        if task == "classification"
        else TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=seed))),
}


# Menu of imputers for the numeric columns, chosen by `imputation.numeric_strategy` in config.yaml (same idea as
# _SCALERS and _ENCODERS). Each entry gets the `imputation` section of the config and a seed. All of them learn from the
# feature columns only, never from the target, so they also run on data to predict. "iterative" is MICE with ONE
# completed dataset; "random_forest" is the missForest idea (each column predicted from the others by a random forest).
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("knn_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}


def build_preprocessor(preprocessing_config: dict, task: str = "classification") -> ColumnTransformer:
    """
    Factory: the unfitted, leak-safe ColumnTransformer described by config.yaml's `preprocessing` section.

      numeric       [winsorize] -> scale -> impute
      log_features  [winsorize] -> log1p -> scale -> impute        (right-skewed money / count columns)
      knn_features  log1p -> [winsorize] -> scale -> KNN impute    (spend columns: gaps filled from similar customers)
      categorical   impute ("missing" is a category) -> encode
      binary + was_missing flags   passed through untouched

    `task` ("classification" | "regression") only matters for the target encoder. Nothing is fitted here
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'")

    cfg = preprocessing_config                     
    imputation = cfg.get("imputation", {})         
    scaler_factory = _SCALERS[cfg["scaler"]]       
    seed = cfg.get("random_state")                

    # The imputer for numeric columns, looked up in the _NUMERIC_IMPUTERS menu (numeric_strategy in config.yaml).
    numeric_strategy = imputation.get("numeric_strategy", "median")
    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}. Options: {list(_NUMERIC_IMPUTERS)}")

    def numeric_imputer():
        return _NUMERIC_IMPUTERS[numeric_strategy](imputation, seed)

    # Returns a NEW scaler each time it is called. The numeric and log branches each need their own,
    # because a scaler stores what it learned and the two branches learn different things.
    def scaler():
        return scaler_factory() if callable(scaler_factory) else scaler_factory

    # The winsorizing step, as a LIST so it can be added to a pipeline or left out.
    def winsor_step():
        out = cfg.get("outliers", {})
        if out.get("method", "none") == "winsorize":
            # a step in a Pipeline is a (name, object) pair
            return [("winsorize", Winsorizer(out.get("lower_quantile", 0.01), out.get("upper_quantile", 0.99)))]
        return []   # outliers.method: "none" -> an empty list adds nothing

    # numeric columns. Cap the extremes, scale, then impute the gaps. The imputer comes LAST because KNN and
    # iterative imputers measure distances / fit regressions, so every column must already be on one scale
    # (the winsorizer and the scalers ignore missing values when they learn their limits).
    numeric_pipeline = Pipeline(
        winsor_step() + [("scale", scaler()), ("impute", numeric_imputer())])

    # skewed money/count columns. Same, with log1p between capping and scaling.
    # feature_names_out="one-to-one" tells scikit-learn the column names don't change (needed for SHAP later).
    log_pipeline = Pipeline(
        winsor_step()
        + [("log", FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one")), ("scale", scaler()),
           ("impute", numeric_imputer())])

    # spend columns whose gaps are filled from the most similar customers (KNN). log1p comes first so the distances
    # are not dominated by the biggest amounts. The neighbours are found among TRAINING rows only.
    knn_features = cfg.get("knn_features", [])
    knn_pipeline = Pipeline(
        [("log", FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one"))]
        + winsor_step()
        + [("scale", scaler()), ("impute", KNNImputer(n_neighbors=imputation.get("knn_neighbors", 5)))])

    # categorical columns. Fill gaps with the text "missing", then encode as numbers.
    # fill_value is only used when the strategy is "constant"; for other strategies it is ignored.
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"),
                                 fill_value=imputation.get("categorical_fill_value", "missing"))),
        ("encode", _ENCODERS[cfg["encoder"]](seed, task)),   # look the encoder up in the menu and build it
    ])

    # Names of the flag columns created earlier by add_missingness_indicators
    indicator_cols = [f"{c}_was_missing" for c in cfg.get("missing_indicator_sources", [])]

    # Put the branches together.
    # Columns not listed anywhere are dropped (the ColumnTransformer default), which is why X can hold extra columns.
    branches = [
        ("numeric", numeric_pipeline, cfg["numeric_features"]),
        ("log", log_pipeline, cfg["log_features"]),
        ("categorical", categorical_pipeline, cfg["categorical_features"]),
        ("flags", "passthrough", cfg.get("binary_features", []) + indicator_cols),
    ]
    if knn_features:
        branches.insert(2, ("knn", knn_pipeline, knn_features))
    return ColumnTransformer(branches)


def imputation_error(X_train: pd.DataFrame, X_val: pd.DataFrame, columns: list, imputation_config: dict = None,
                     strategies: list = None, n_hidden: int = 200, seed: int = 0) -> pd.DataFrame:
    """
    Not used by the pipeline: a check for the report. Mean absolute error of each numeric imputer's guesses for
    values that are known but hidden on purpose.

    `n_hidden` known values of each column in `columns` are hidden (set to NaN) in `X_val`; every imputer in
    _NUMERIC_IMPUTERS is fitted on `X_train` (scaled first, as in the pipeline) and fills them back; the guesses are
    compared with the truth in the original units. Both frames must hold ONLY the columns the imputer is allowed to see
    (e.g. one branch of the ColumnTransformer), without columns built from the hidden ones (e.g. overdue_ratio).
    Returns one row per column and one column per imputer (lower is better).
    """
    rng = np.random.default_rng(seed)
    X_hidden, truth = X_val.copy(), {}
    for column in columns:
        hidden = rng.choice(X_hidden.index[X_hidden[column].notna()], n_hidden, replace=False)
        truth[column] = X_hidden.loc[hidden, column].copy()
        X_hidden.loc[hidden, column] = np.nan

    errors = {}
    for strategy in strategies or list(_NUMERIC_IMPUTERS):
        steps = Pipeline([("scale", RobustScaler()),
                          ("impute", _NUMERIC_IMPUTERS[strategy](imputation_config or {}, 42))]).fit(X_train)
        filled = pd.DataFrame(steps["scale"].inverse_transform(steps.transform(X_hidden)),
                              index=X_hidden.index, columns=X_hidden.columns)
        errors[strategy] = {c: (filled.loc[v.index, c] - v).abs().mean() for c, v in truth.items()}
    return pd.DataFrame(errors)