"""
Predict with the models saved by main.py. Nothing is trained here.

    python predict.py batch  Project_data/test.csv results/submission.csv
    python predict.py single new_purchase.json
"""
import argparse
import json
import sys

import joblib
import pandas as pd
import yaml

from src.preprocessing import prepare_dataset, split_features_target
from src.results import save_submission

OPTIONAL_COLUMNS = {"ID", "random_noise"}     


def load_artifacts(config: dict):
    """Fitted classifier, regressor and decision threshold saved by main.py."""
    models_dir = config.get("output", {}).get("models_dir", "models")
    try:
        clf = joblib.load(f"{models_dir}/classifier.joblib")
        reg = joblib.load(f"{models_dir}/regressor.joblib")
        with open(f"{models_dir}/threshold.json") as f:
            threshold = json.load(f)["threshold"]
    except FileNotFoundError as error:
        sys.exit(f"Model file not found ({error.filename}). Run `python main.py` first to train and save the models.")
    return clf, reg, float(threshold)


def required_columns(config: dict) -> list:
    """Raw columns a purchase must contain: the header of the Kaggle test file, minus the optional ones."""
    try:
        header = pd.read_csv(config["data"]["test_path"], nrows=0).columns
    except FileNotFoundError:
        return []                                   # no test file to read the header from: skip the column check
    return [c for c in header if c not in OPTIONAL_COLUMNS]


def numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    A purchase read from JSON keeps `null` (e.g. no previous purchase for a new customer) as an object column, so
    pandas does not see the numbers. Every column whose values are all numbers or empty becomes numeric, as when
    the same row is read from a CSV. Text columns (date, categories) are left as they are.
    """
    out = df.copy()
    for col in out.columns:
        as_number = pd.to_numeric(out[col], errors="coerce")
        if as_number.notna().sum() == out[col].notna().sum():
            out[col] = as_number
    return out


def score(df_raw: pd.DataFrame, clients: pd.DataFrame, clf, reg, config: dict):
    """Cleans like training (no row is ever dropped) and returns extras, P(repeat) and spend if the customer returns."""
    missing = [c for c in required_columns(config) if c not in df_raw.columns]
    if missing:
        sys.exit(f"The input is missing required columns: {missing}")
    df = df_raw.copy()
    if config["data"]["id_column"] not in df.columns:
        df[config["data"]["id_column"]] = range(len(df))
    prepared = prepare_dataset(df, clients, config, training=False)
    X, _, extras = split_features_target(prepared, config["data"])
    return extras, clf.predict_proba(X)[:, 1], reg.predict(X)


def main():
    parser = argparse.ArgumentParser(description="Predict repeat purchase (90 days) and spend with the saved models.")
    sub = parser.add_subparsers(dest="mode", required=True)
    batch = sub.add_parser("batch", help="predict every row of a CSV")
    batch.add_argument("input")
    batch.add_argument("output", nargs="?", default=None, help="Kaggle file path (default: output.submission_path)")
    single = sub.add_parser("single", help="predict one purchase described in a JSON file")
    single.add_argument("json_file")
    args = parser.parse_args()

    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    clf, reg, threshold = load_artifacts(config)
    clients = pd.read_csv(config["data"]["clients_path"])
    data_cfg = config["data"]

    if args.mode == "batch":
        df_raw = pd.read_csv(args.input)
        extras, proba, spend = score(df_raw, clients, clf, reg, config)
        if len(proba) != len(df_raw):
            sys.exit(f"Row count mismatch: {len(df_raw)} rows in, {len(proba)} out. Nothing saved.")
        path = args.output or config.get("output", {}).get("submission_path", "results/submission.csv")
        preds = save_submission(path, extras, proba, spend, data_cfg, threshold)
        print(f"{len(preds)} rows in, {len(df_raw)} rows expected | {int(preds[data_cfg['target_clf']].sum())} "
              f"predicted to return -> {path} (+ _spend and _full files)")
        if len(preds) != len(df_raw):
            sys.exit("Row count mismatch: a row was lost.")
    else:
        with open(args.json_file, encoding="utf-8") as f:
            df_raw = numeric_columns(pd.DataFrame([json.load(f)]))
        extras, proba, spend = score(df_raw, clients, clf, reg, config)
        p, s = float(proba[0]), max(float(spend[0]), 0.0)
        will_return = p >= threshold
        print(f"Probability of a repeat purchase within 90 days: {p:.1%}  (decision threshold {threshold:.2f})")
        print(f"Decision: {'WILL buy again' if will_return else 'will NOT buy again'}")
        print(f"Expected spend in the next 90 days: {p * s:,.2f} EUR  (if the customer returns: {s:,.2f} EUR)")


if __name__ == "__main__":
    main()