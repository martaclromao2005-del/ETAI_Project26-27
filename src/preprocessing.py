"""Cleaning (stateless, row-level) and preprocessing (stateful, fitted on train only).

Stateless steps run identically in training, batch prediction and the single-customer
interface. Stateful steps live inside one ColumnTransformer, so cross-validation refits
them per fold and nothing leaks from validation or test rows.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler, TargetEncoder)

from .data import join_customers
from .features import add_features


# --------------------------------------------------------------------------- cleaning
def drop_empty_rows(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Train only. Rows where (almost) every predictor is missing carry no information, 
    so they are dropped. Targets and id columns are ignored."""
    #Threshold for the fraction of missing predictors is set in the config file.
    d = cfg["data"]
    ignore = {d["id_column"], d["customer_column"], *d["targets"].values()}
    predictors = [c for c in df.columns if c not in ignore]
    missing_share = df[predictors].isna().mean(axis=1)
    return df[missing_share < cfg["cleaning"]["empty_row_threshold"]].copy()


def drop_duplicate_rows(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Train only: exact duplicates and repeated ids."""
    out = df.drop_duplicates()
    return out.drop_duplicates(subset=cfg["data"]["id_column"], keep="first")


def repair_history(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Repairs or blanks values that are logically impossible (about 2.8% of train rows).

    Detection uses consistency rules between columns, not per-column min/max, because
    several corruptions stay inside every plausible per-column range:
      * prior_mean_purchase_value: sentinels, sign flips and inflated values (mean outside
        [min, max]). It equals prior_total_spend / prior_purchase_count, so it is recomputed.
      * spend_365d: sentinel -> NaN, sign flip -> abs, then NaN if it breaks
        spend_180d <= spend_365d <= prior_total_spend.
      * days_since_previous_purchase / prior_mean_gap_days: the placeholder -4 -> NaN.
    Touched rows are flagged (history_corrupted); counts go to df.attrs['repair_report'].
    """
    c = cfg["cleaning"]
    thr, tol = c["sentinel_threshold"], c["tolerance"]
    df = df.copy()
    derived_mean = df["prior_total_spend"] / df["prior_purchase_count"].replace(0, np.nan)
    flag, report = pd.Series(False, index=df.index), {}

    pm = df["prior_mean_purchase_value"]
    pm_bad = pm.notna() & derived_mean.notna() & ((pm - derived_mean).abs() > tol)
    df["prior_mean_purchase_value"] = derived_mean
    report["prior_mean_purchase_value (recomputed)"] = int(pm_bad.sum())
    flag |= pm_bad

    raw365 = df["spend_365d"]
    sentinel = raw365 >= thr
    fixed = raw365.where(~sentinel).abs()
    out_of_bounds = fixed.notna() & ((fixed > df["prior_total_spend"] + tol) | (fixed < df["spend_180d"] - tol))
    touched = sentinel | (raw365 < 0) | out_of_bounds
    df["spend_365d"] = fixed.where(~out_of_bounds)
    report["spend_365d (sentinel / sign / out of bounds)"] = int(touched.sum())
    flag |= touched

    for col in ("days_since_previous_purchase", "prior_mean_gap_days"):
        neg = df[col] < 0
        df.loc[neg, col] = np.nan
        report[f"{col} (-4 placeholder)"] = int(neg.sum())
        flag |= neg

    df["history_corrupted"] = flag.astype(int)
    df.attrs["repair_report"] = report
    return df


def clean_dataset(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Row-preserving and target-agnostic: runs unchanged on data to predict."""
    out = df.copy()
    out[cfg["data"]["date_column"]] = pd.to_datetime(out[cfg["data"]["date_column"]])
    return repair_history(out, cfg)


def prepare_dataset(raw: pd.DataFrame, customers: pd.DataFrame, cfg: dict,
                    is_train: bool, verbose: bool = False) -> pd.DataFrame:
    """raw rows -> clean + customer columns + engineered features.
    `customers` must already be cleaned (data.clean_customers)."""
    df = raw
    if is_train:
        df = drop_duplicate_rows(drop_empty_rows(df, cfg), cfg)
    df = clean_dataset(df, cfg)
    if verbose:
        print(f"  rows {len(raw)} -> {len(df)}")
        for k, v in df.attrs.get("repair_report", {}).items():
            print(f"  repaired {k}: {v}")
    df = join_customers(df, customers, cfg)
    if cfg["features"]["engineered"]:
        df = add_features(df, cfg["data"]["date_column"])
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- X / y and splits
def regression_rows(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows usable to train the spend model: customers who returned AND have a recorded spend.
    (196 train rows have repeat=1 but no spend; they cannot teach the regressor anything.)"""
    return df[df[cfg["data"]["targets"]["regression"]].notna()].copy()


def split_features_target(df: pd.DataFrame, cfg: dict, task: str):
    """(X, y) for a task. y is None on label-free data. Both targets are always removed
    from X: spend_next_90d is a direct leak for the classifier."""
    d = cfg["data"]
    target = d["targets"][task]
    drop = set(d["drop_columns"]) | set(d["targets"].values())
    if cfg["cleaning"]["drop_random_noise"]:
        drop.add("random_noise")
    X = df[[c for c in df.columns if c not in drop]]
    y = df[target] if target in df.columns else None
    return X, y


def split_dev_test(df: pd.DataFrame, cfg: dict):
    """Temporal split: the most recent `holdout_fraction` of dates is the locked test set.
    Dev rows closer than `gap_days` to the cut are purged, because their 90-day label window
    overlaps the test period. Mirrors the real situation (test.csv is in the future)."""
    v, date = cfg["validation"], pd.to_datetime(df[cfg["data"]["date_column"]])
    cut = date.quantile(1 - v["holdout_fraction"])
    gap = pd.Timedelta(days=v["gap_days"])
    return df[date < cut - gap].copy(), df[date >= cut].copy()


def temporal_cv_splits(df: pd.DataFrame, cfg: dict):
    """Expanding-window CV with purging. Returns [(train_idx, val_idx), ...] of positions in
    `df`, directly usable as `cv=` in scikit-learn and Optuna. `df` need not be sorted."""
    v = cfg["validation"]
    t = pd.to_datetime(df[cfg["data"]["date_column"]]).astype("datetime64[ns]").astype("int64").to_numpy()
    edges = np.quantile(t, np.linspace(0, 1, v["n_splits"] + 2))
    gap = pd.Timedelta(days=v["gap_days"]).value
    folds = []
    for k in range(1, v["n_splits"] + 1):
        last = k == v["n_splits"]
        train_idx = np.where(t < edges[k] - gap)[0]
        val_idx = np.where((t >= edges[k]) & ((t <= edges[k + 1]) if last else (t < edges[k + 1])))[0]
        folds.append((train_idx, val_idx))
    return folds


# --------------------------------------------------------------------------- stateful transformers
class _NamesMixin:
    """Remembers input feature names so get_feature_names_out also works when scikit-learn
    calls it without arguments (pandas output mode)."""

    def _remember(self, X):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object) if isinstance(X, pd.DataFrame) else None

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if self.feature_names_in_ is not None:
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class SkewedLog(_NamesMixin, BaseEstimator, TransformerMixin):
    """log1p on the columns that are non-negative and skewed in the *training* data."""

    def __init__(self, skew_threshold=2.0):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        self._remember(X)
        X = pd.DataFrame(X).astype(float)
        self.mask_ = ((X.min() >= 0) & (X.skew() > self.skew_threshold)).to_numpy()
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[:, self.mask_] = np.log1p(np.clip(X[:, self.mask_], 0, None))
        return X


class Winsorizer(_NamesMixin, BaseEstimator, TransformerMixin):
    """Clips each column to its training quantiles (NaN-safe)."""

    def __init__(self, quantiles=(0.01, 0.99)):
        self.quantiles = quantiles

    def fit(self, X, y=None):
        self._remember(X)
        X = pd.DataFrame(X).astype(float)
        self.lo_ = X.quantile(self.quantiles[0]).to_numpy()
        self.hi_ = X.quantile(self.quantiles[1]).to_numpy()
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


# --------------------------------------------------------------------------- preprocessor
_SCALERS = {"none": None, "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def _identity():
    return FunctionTransformer(feature_names_out="one-to-one")


def _encoder(p: dict, seed: int):
    freq = p["rare_min_frequency"]
    name = p["encoder"]
    if name == "onehot":
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=freq, sparse_output=False)
    if name == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, min_frequency=freq)
    if name == "frequency":
        return FrequencyEncoder()
    if name == "target":  # cross-fitted by scikit-learn: a row's encoding never uses its own label
        return TargetEncoder(target_type="auto", shuffle=True, random_state=seed)
    raise ValueError(f"unknown encoder {name!r}")


class FrequencyEncoder(_NamesMixin, BaseEstimator, TransformerMixin):
    """Category -> its relative frequency in train; unseen categories -> 0."""

    def fit(self, X, y=None):
        self._remember(X)
        X = pd.DataFrame(X)
        self.maps_ = [X[c].value_counts(normalize=True).to_dict() for c in X.columns]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([X[c].map(m).fillna(0.0).to_numpy(float) for c, m in zip(X.columns, self.maps_)])


def build_preprocessor(cfg: dict, X: pd.DataFrame, profile: str = "tree") -> ColumnTransformer:
    """Unfitted ColumnTransformer for `profile` (see config preprocessing.profiles).
    `X` is only inspected for column names and dtypes, never for statistics."""
    base = {k: v for k, v in cfg["preprocessing"].items() if k != "profiles"}
    p = {**base, **cfg["preprocessing"]["profiles"][profile]}

    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]

    steps = []
    if p["log_skewed"]:
        steps.append(("log", SkewedLog(p["skew_threshold"])))
    if p["winsorize"]:
        steps.append(("winsor", Winsorizer(tuple(p["winsor_quantiles"]))))
    if p["numeric_imputation"] != "none":
        steps.append(("impute", SimpleImputer(strategy=p["numeric_imputation"],
                                              add_indicator=p["missing_indicators"])))
    scaler = _SCALERS[p["scaler"]]
    if scaler is not None:
        steps.append(("scale", scaler()))
    numeric_pipe = Pipeline(steps) if steps else _identity()

    cat_imputer = SimpleImputer(strategy="constant", fill_value="missing") \
        if p["categorical_imputation"] == "constant" else SimpleImputer(strategy="most_frequent")
    categorical_pipe = Pipeline([("impute", cat_imputer), ("encode", _encoder(p, cfg["seed"]))])

    ct = ColumnTransformer([("numeric", numeric_pipe, num), ("categorical", categorical_pipe, cat)],
                           remainder="drop", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")
