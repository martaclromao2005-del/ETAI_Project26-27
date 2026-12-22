"""Saving each run: its scores to the runs table, its full report to disk, and the prediction files."""
import os

import numpy as np
import pandas as pd

from src.evaluate import train_window
from src.model import build_selector, enabled_for, selection_label, value_for


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def save_run(results_dir: str, run: str, config: dict, report_text: str, task: str = "classification") -> str:
    """
    Writes the run's settings and full report to `results_dir/run_<run>.txt` (the folder is created if needed)
    and returns the path. `task` selects the model and evaluation sections of the config.
    """
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    cv, model, evaluation = config["cv"], config["model"][task], config["evaluation"][task]
    tuning = config.get("tuning", {})
    tuning_line = (f"Optuna, {value_for(tuning['n_trials'], task)} trials x {tuning['n_splits']} inner folds, nested CV  "
                   f"random_state={tuning['random_state']}" if enabled_for(tuning.get("enabled"), task) else "off")
    selection = config.get("feature_selection") or {}
    selection_line = (f"{selection_label(build_selector(selection, task))} (inside the pipeline)"
                      if enabled_for(selection.get("enabled"), task) else "off")
    recency = (config.get("recency_weights") or {}).get(task) or {}
    recency_line = f"half-life {recency['half_life_years']} years" if recency.get("enabled") else "off"
    window = train_window(cv, task)
    prep = config["preprocessing"]
    header = (
        f"Run: {run}  (task: {task})\n"
        f"Model: {model['type']}  params={model.get('params')}"
        + (f"  log_target={model.get('log_target')}" if task == "regression" else "") + "\n"
        f"Preprocessing: encoder={prep['encoder']}  scaler={prep['scaler']}  "
        f"outliers={prep.get('outliers', {}).get('method', 'none')}  "
        f"imputation={prep.get('imputation', {}).get('numeric_strategy')}\n"
        f"CV: {cv['n_splits']} {cv.get('type', 'time_series')} folds  gap_days={cv.get('gap_days')}  "
        f"training window: {'last ' + str(window) + ' years' if window else 'all years'}\n"
        f"Metrics: {evaluation['metrics']}  selection metric: {evaluation['selection_metric']}\n"
        f"Feature selection: {selection_line}\n"
        f"Recency weights: {recency_line}\n"
        f"Tuning: {tuning_line}\n"
        f"Locked test set: latest {config['test_set']['size']:.0%} of the rows, "
        f"buffer={config['test_set']['buffer_days']} days (assessed once at the end; never used to fit, tune or choose)\n"
        + "=" * 60 + "\n\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + report_text)
    return path


def _with_suffix(path: str, suffix: str) -> str:
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext}"


def save_submission(path: str, extras_test: pd.DataFrame, clf_proba, reg_pred, data_config: dict,
                    threshold: float = 0.5) -> pd.DataFrame:
    """
    Writes the prediction files and returns the full predictions table (one row per input row, sorted by ID).

      path                      Kaggle file: ID, repeat_purchase_90d (0/1 at `threshold`)
      <path>_spend.csv          ID, repeat_purchase_90d, spend_next_90d -- ONLY rows predicted to return
      <path>_full.csv           every row: label, probability, spend if the customer returns, expected spend
                                (probability x spend), for the dashboard and the client interface

    The regression model learned only from returning customers, so its output is the spend GIVEN a return;
    it is reported (clipped at 0 EUR) only for rows the classifier predicts to return.
    """
    id_col, clf_target, reg_target = data_config["id_column"], data_config["target_clf"], data_config["target_reg"]
    proba = np.asarray(clf_proba, dtype=float)
    label = (proba >= threshold).astype(int)
    spend_if_returns = np.clip(np.asarray(reg_pred, dtype=float), 0, None)

    preds = pd.DataFrame({
        id_col: extras_test[id_col].to_numpy(),
        clf_target: label,
        "repeat_probability": proba,
        reg_target: np.where(label == 1, spend_if_returns, np.nan),
        "spend_if_returns": spend_if_returns,
        "expected_spend": proba * spend_if_returns,
    }).sort_values(id_col).reset_index(drop=True)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    preds[[id_col, clf_target]].to_csv(path, index=False)
    preds.loc[preds[clf_target] == 1, [id_col, clf_target, reg_target]].to_csv(_with_suffix(path, "_spend"), index=False)
    preds.to_csv(_with_suffix(path, "_full"), index=False)
    return preds