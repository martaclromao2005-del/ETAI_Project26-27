"""
Leakage checks: `python check_leakage.py` (after `python main.py`, which saves the models used in check 5).

Each check prints PASS or FAIL; the script exits with code 1 if any check fails.
  1. The model inputs contain no target, identifier or date column.
  2. Cleaning and the fixed-formula features use only the row itself: preparing a subset of the rows gives the
     same values as preparing the whole file.
  3. The locked test set comes after the development rows, 90 days apart, with no shared row.
  4. In every cross-validation fold, the training rows end at least 90 days before the validation rows start
     (their 90-day target window is closed before validation begins), for both tasks.
  5. A Kaggle test row is predicted using only itself, the training data and clientes.csv: predicting the rows
     one at a time, or in a shuffled order, gives the same probabilities and spends as predicting them together.
"""
import sys

import numpy as np
import pandas as pd

from main import load_config
from predict import load_artifacts, score
from src.data import load_data
from src.evaluate import build_cv_splitter
from src.preprocessing import (prepare_dataset, regression_mask, split_features_target, split_trainval_test,
                               task_preprocessing)

# The target looks 90 days ahead (problem statement), so this gap is fixed here on purpose: it must not come from
# config.yaml, or a config with the purge switched off would also lower the bar these checks test against.
TARGET_WINDOW = pd.Timedelta(days=90)
FEATURE_LISTS = ["numeric_features", "log_features", "knn_features", "categorical_features", "binary_features"]
results = []


def report(name: str, passed: bool, detail: str):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}\n       {detail}")


def main():
    config = load_config()
    data_cfg, split_cfg = config["data"], config["test_set"]
    id_col, date_col = data_cfg["id_column"], data_cfg["date_column"]
    gap = TARGET_WINDOW

    df_raw, df_test_raw, clients = load_data(data_cfg["train_path"], data_cfg["test_path"], data_cfg["clients_path"])
    prepared = prepare_dataset(df_raw, clients, config, training=True)
    X, y, extras = split_features_target(prepared, data_cfg)

    # 1. No answer, identifier or date among the model inputs
    forbidden = {data_cfg["target_clf"], data_cfg["target_reg"], id_col, data_cfg["customer_column"], date_col}
    used = set(X.columns)
    for task in ("classification", "regression"):
        prep_cfg = task_preprocessing(config["preprocessing"], task)
        used |= {c for key in FEATURE_LISTS for c in (prep_cfg.get(key) or [])}
    found = sorted(forbidden & used)
    report("1. Model inputs contain no target, identifier or date",
           not found, f"forbidden columns found: {found}" if found else f"{len(X.columns)} input columns checked")

    # 2. Row-wise preparation: the newest half of the file, prepared alone, matches the whole file prepared at once
    half = df_raw.sort_values(date_col).iloc[len(df_raw) // 2:]
    alone = prepare_dataset(half, clients, config, training=True).set_index(id_col)
    together = prepared.set_index(id_col).loc[alone.index, alone.columns]
    same = together.equals(alone) or np.allclose(
        together.select_dtypes("number").to_numpy(dtype=float), alone.select_dtypes("number").to_numpy(dtype=float),
        equal_nan=True) and together.select_dtypes(exclude="number").fillna("").equals(
        alone.select_dtypes(exclude="number").fillna(""))
    report("2. Cleaning and fixed features use only the row itself",
           same, f"{len(alone)} rows prepared alone vs inside the whole file: "
                 f"{'identical' if same else 'DIFFERENT'}")

    # 3. Locked test set: later, 90 days apart, no shared row
    X_dev, X_lock, y_dev, y_lock, extras_dev, extras_lock = split_trainval_test(
        X, y, extras, date_column=date_col, test_size=split_cfg["size"], buffer_days=split_cfg["buffer_days"])
    dev_end, lock_start = extras_dev[date_col].max(), extras_lock[date_col].min()
    shared = set(extras_dev[id_col]) & set(extras_lock[id_col])
    report("3. Locked test set is later than the development rows, with a 90-day gap",
           dev_end + gap <= lock_start and not shared,
           f"last development row {dev_end.date()}, first locked row {lock_start.date()} "
           f"({(lock_start - dev_end).days} days apart), shared rows: {len(shared)}")

    # 4. Purge inside cross-validation, for both tasks (regression uses only the customers who returned)
    reg_dev = regression_mask(y_dev, data_cfg)
    for task, dates in (("classification", extras_dev[date_col]), ("regression", extras_dev.loc[reg_dev, date_col])):
        cv = build_cv_splitter(config["cv"], task)
        dates = dates.reset_index(drop=True)
        gaps = []
        for train_idx, val_idx in cv.split(np.zeros(len(dates)), groups=dates.to_numpy()):
            gaps.append((dates.iloc[val_idx].min() - dates.iloc[train_idx].max()).days)
        report(f"4. Purged CV folds ({task}): training ends >= 90 days before validation starts",
               min(gaps) >= gap.days, f"days between last training row and first validation row, per fold: {gaps}")

    # 5. Kaggle rows are predicted independently of each other
    clf, reg, _ = load_artifacts(config)
    _, proba_all, spend_all = score(df_test_raw, clients, clf, reg, config)
    order = np.random.default_rng(42).permutation(len(df_test_raw))
    _, proba_shuffled, spend_shuffled = score(df_test_raw.iloc[order], clients, clf, reg, config)
    sample = np.random.default_rng(0).choice(len(df_test_raw), size=50, replace=False)
    single = [score(df_test_raw.iloc[[i]], clients, clf, reg, config) for i in sample]
    proba_single = np.array([p[0] for _, p, _ in single])
    spend_single = np.array([s[0] for _, _, s in single])
    independent = (np.allclose(proba_shuffled, proba_all[order]) and np.allclose(spend_shuffled, spend_all[order])
                   and np.allclose(proba_single, proba_all[sample]) and np.allclose(spend_single, spend_all[sample]))
    report("5. Each Kaggle row is predicted from itself, the training data and clientes.csv only",
           independent, f"all {len(df_test_raw)} rows in a shuffled order and 50 rows one at a time give "
                        f"{'the same' if independent else 'DIFFERENT'} predictions as all rows together")

    print(f"\n{sum(results)} of {len(results)} checks passed.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
