"""Saving each run: its scores to the runs table, its full report to disk, and test submissions."""
import os

import numpy as np
import pandas as pd


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def save_run(results_dir: str, run: str, config: dict, report_text: str, task: str = "classification") -> str:
    """
    Writes the run's settings and full report to `results_dir/run_<run>.txt` (the folder is
    created if needed) and returns the path.
    """
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    cv = config["cv"]
    model_cfg = config["model"][task] if task in config.get("model", {}) else config["model"]
    tuning = config.get("tuning", {})
    tuning_line = (
        f"Optuna, {tuning['n_trials']} trials x {tuning['n_splits']} folds, nested CV  "
        f"random_state={tuning['random_state']}"
        if tuning.get("enabled")
        else "off"
    )
    selection = config.get("feature_selection") or {}
    selection_line = (
        f"VoteSelector, min_votes={selection.get('min_votes', 2)} (before tuning)"
        if selection.get("enabled")
        else "off"
    )
    cv_desc = (
        f"{cv['n_splits']} time-series folds (gap_days={cv.get('gap_days', 90)})"
        if cv.get("type") == "time_series"
        else f"{cv['n_splits']} stratified folds  shuffle={cv.get('shuffle', True)}  random_state={cv.get('random_state')}"
    )
    header = (
        f"Run: {run}  (task: {task})\n"
        f"Model: {model_cfg['type']}  params={model_cfg.get('params')}\n"
        f"Preprocessing: encoder={config['preprocessing']['encoder']}  "
        f"scaler={config['preprocessing']['scaler']}\n"
        f"CV: {cv_desc}\n"
        f"Locked test set: size={config['test_set']['size']}  "
        f"buffer_days={config['test_set'].get('buffer_days', 90)}  (not evaluated during tuning)\n"
        f"Feature selection: {selection_line}\n"
        f"Tuning: {tuning_line}\n"
        + "=" * 60 + "\n\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(header + report_text)
    return path


def save_submission(
    path: str,
    extras_test: pd.DataFrame,
    clf_proba: np.ndarray,
    reg_pred: np.ndarray,
    data_config: dict,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Builds coherent predictions for `test.csv`:
      - `repeat_purchase_90d`: 1 if `clf_proba >= threshold` else 0
      - `spend_next_90d`: predicted EUR spend if predicted to return, else 0.0
    Writes the Kaggle 2-column file (`ID,repeat_purchase_90d`) to `path` and the full joint
    forecast alongside it (`<stem>_full.csv`). Returns the full predictions DataFrame.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    id_col = data_config["id_column"]
    clf_col = data_config["target_clf"]
    reg_col = data_config["target_reg"]

    will_return = (np.asarray(clf_proba) >= threshold).astype(int)
    coherent_spend = np.where(will_return == 1, np.clip(np.asarray(reg_pred, dtype=float), 0.0, None), 0.0)

    full_df = pd.DataFrame({
        id_col: extras_test[id_col].values,
        clf_col: will_return,
        f"{clf_col}_prob": np.round(clf_proba, 6),
        reg_col: np.round(coherent_spend, 2),
    })

    # Kaggle-compliant submission (ID, repeat_purchase_90d)
    full_df[[id_col, clf_col]].to_csv(path, index=False)

    # Joint classification + regression forecast
    base, ext = os.path.splitext(path)
    full_df.to_csv(f"{base}_full{ext or '.csv'}", index=False)
    return full_df