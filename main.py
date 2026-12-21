"""
Entry point: `python main.py` trains the tasks listed under `tasks:` in config.yaml (both by default);
`python main.py --task classification` (or regression, or both) overrides that list. A task that is not trained
reuses its saved model from models/ for the prediction files.

load config -> load and clean data (drop empty and duplicate rows: training only) -> features/target
-> lock the test set (the latest rows, with a 90-day buffer) -> for each task (classification, then regression
on the customers who return):
   cross-validate the pipeline (preprocessing, feature selection if enabled, model) on the development set,
   on several metrics, with the no-model floor on the same purged time-series folds
   -> [if tuning is enabled: nested CV of the tuning procedure, then tuning on all development rows]
   -> out-of-fold reports -> refit on the development rows -> one assessment on the locked test set
   -> scoreboard + full report -> final refit on all labelled rows
-> save the fitted pipelines -> predict the Kaggle test file and write the submission files
-> [if explain.enabled: explanations of the saved models (SHAP, LIME, permutation importance) in results/shap/]
"""
import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime

import joblib
import numpy as np
import optuna
import yaml
from sklearn.base import clone
from sklearn.metrics import f1_score

from src.data import load_data
from src.evaluate import (build_cv_splitter, build_scorers, cross_validate_pipeline, cv_report, fairness_report,
                          holdout_report, oof_classification_report, oof_regression_report, recent_rows, train_window,
                          best_f1_threshold, fold_thresholds, threshold_report)
from src.model import (build_pipeline, build_selector, date_fit_params, enabled_for, selection_label,
                       selection_method, value_for)
from src.preprocessing import (check_feature_columns, task_preprocessing, prepare_dataset, regression_mask, split_features_target,
                               split_trainval_test)
from src.results import save_run, save_scores, save_submission
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_search_space(config: dict, task: str) -> dict:
    """
    The tuning search space of this task's model, plus the feature-selection one if it is enabled. Spaces are
    written `model__<param>` in config.yaml; with a log-transformed regression target the model sits inside a
    TransformedTargetRegressor, so `model__<param>` becomes `model__regressor__<param>`.
    """
    model_cfg = config["model"][task]
    spaces = (config["tuning"].get("search_spaces") or {}).get(task) or {}
    if model_cfg["type"] not in spaces:
        raise ValueError(f"tuning is enabled but config.yaml has no tuning.search_spaces.{task}.{model_cfg['type']}. "
                         f"Add one, or set tuning.enabled: false.")
    space = dict(spaces[model_cfg["type"]])
    if task == "regression" and model_cfg.get("log_target", False):
        space = {(k.replace("model__", "model__regressor__", 1) if k.startswith("model__") else k): v
                 for k, v in space.items()}
    selection_config = config.get("feature_selection") or {}
    if enabled_for(selection_config.get("enabled", False), task):       # only the chosen method's settings
        method = selection_method(selection_config, task)
        space.update((selection_config.get("search_space") or {}).get(method) or {})
    return space


def choose_threshold(setting, y_true, proba, fold_ids=None) -> float:
    """
    The decision threshold for the classification model (Kaggle scores F1, so the cut matters as much as the model).
      a number -> that fixed threshold (e.g. 0.5)
      "auto"   -> the F1-maximising threshold on the out-of-fold probabilities. With `fold_ids`, the MEDIAN of the
                  best threshold of each fold: the F1 curve is flat near its peak, so one pooled maximum is mostly
                  noise, and the median of the folds moves less between runs.
    """
    if setting != "auto":
        return float(setting)
    if fold_ids is None:
        return best_f1_threshold(y_true, proba)
    return float(np.round(np.median(fold_thresholds(y_true, proba, fold_ids)), 2))


def features_text(value) -> str:
    """The scoreboard's features column: "50", "50->36", or "?" for runs from before it was recorded."""
    if value != value:                                  # NaN
        return "?"
    try:
        return str(int(float(value)))
    except ValueError:
        return str(value)


def run_task(task: str, dev: tuple, lock: tuple, full: tuple, config: dict, run: str, cache_dir: str):
    """
    Cross-validation, tuning, reports, assessment on the locked test set and logging for one task.
    dev = (X, y, dates) development rows; lock = (X, y) locked test rows; full = (X, y, dates) every labelled row.
    Returns (final fitted pipeline, decision threshold -- None for regression).
    """
    X_dev, y_dev, dates_dev = dev
    X_lock, y_lock = lock
    X_full, y_full, dates_full = full
    model_cfg, eval_cfg = config["model"][task], config["evaluation"][task]
    model_type = model_cfg["type"]
    metrics, selection_metric = eval_cfg["metrics"], eval_cfg["selection_metric"]
    scorers = build_scorers(metrics)
    cv_config = config["cv"]
    window = train_window(cv_config, task)               # None = expanding window (all past years train)
    window_label = f"last {window} years" if window else "all years"
    cv = build_cv_splitter(cv_config, task)
    n_jobs = cv_config.get("n_jobs", 1)
    groups = dates_dev.to_numpy()
    selection_config = config.get("feature_selection") or {}
    selection_enabled = enabled_for(selection_config.get("enabled", False), task)
    group_col = config["data"].get("group_column", "is_first_purchase")
    results_cfg = config.get("output", {})

    print("\n" + "=" * 70)
    print(f"{task.upper()}   |   model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold {cv_config.get('type', 'time_series')} CV   |   feature selection: "
          f"{selection_label(build_selector(selection_config, task) if selection_enabled else None)}")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_lock)} locked test rows (not used until the end)"
          f"   |   training window: {window_label}")

    prep_cfg = task_preprocessing(config["preprocessing"], task)                  # shared settings + this task's features
    recency_cfg = (config.get("recency_weights") or {}).get(task) or {}
    recency = f"half-life {recency_cfg['half_life_years']}y" if recency_cfg.get("enabled", False) else "off"
    imputer = (prep_cfg.get("imputation") or {}).get("numeric_strategy", "median")
    outliers = (prep_cfg.get("outliers") or {}).get("method", "none")
    n_features = (sum(len(prep_cfg.get(key) or []) for key in
                      ["numeric_features", "log_features", "knn_features", "categorical_features", "binary_features"])
                  + len(prep_cfg.get("missing_indicator_sources") or []))
    print(f"Preprocessing: encoder {prep_cfg['encoder']} | scaler {prep_cfg['scaler']} | imputer {imputer} | "
          f"outliers {outliers} | {n_features} input columns (with the missing-value flags)")
    print(f"Recency weights: {recency}")
    pipeline = build_pipeline(prep_cfg, model_cfg, selection_config, task=task, memory=cache_dir,
                              recency_config=recency_cfg)
    floor_pipeline = build_pipeline(prep_cfg, {"type": "dummy"}, task=task)
    floor_scores, _, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv, {selection_metric: scorers[selection_metric]},
                                                 selection_metric, groups=groups, task=task, n_jobs=n_jobs)
    fold_scores, oof_preds, oof_mask = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, selection_metric,
                                                               groups=groups, task=task, n_jobs=n_jobs)
    # config_params: the CV score with the settings written in config.yaml (a fixed `k` for the selection step),
    # before any tuning; with tuning on, `mean` is the tuned (nested-CV) score
    floor, config_params = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print("\nDefault hyperparameters (config.yaml)")
    print(f"  {selection_metric}: {config_params:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from config.yaml: {model_cfg.get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    tuning_config = config.get("tuning", {})
    tuning_enabled = enabled_for(tuning_config.get("enabled", False), task)
    study = None
    if tuning_enabled:
        search_space = get_search_space(config, task)
        n_trials, tuning_seed = value_for(tuning_config["n_trials"], task), tuning_config["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        inner_cv = build_cv_splitter({"type": cv_config.get("type", "time_series"), "n_splits": tuning_config["n_splits"],
                                      "gap_days": tuning_config.get("gap_days", cv_config.get("gap_days", 90)),
                                      "max_train_years": window, "random_state": tuning_seed})

        # Honest estimate on the same outer folds; its out-of-fold predictions feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_preds, oof_mask = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric, search_space, n_trials, tuning_seed,
            groups=groups, task=task, n_jobs=n_jobs)
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric], search_space,
                                        n_trials, tuning_seed, groups=groups, task=task, n_jobs=n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            short = name.replace("model__", "").replace("regressor__", "")
            print(f"    {short:<28s} {value:.4g}" if isinstance(value, float) else f"    {short:<28s} {value}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<28s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")

    # Out-of-fold reports (the earliest development rows are never validated, hence the mask)
    seen = np.flatnonzero(oof_mask)
    y_oof, p_oof, X_oof = y_dev.to_numpy()[seen], oof_preds[seen], X_dev.iloc[seen]
    threshold = None
    f1_scores = {}                                      # classification only: goes to the scoreboard
    if task == "classification":
        # Which outer fold validated each out-of-fold row (-1 = never validated), for the per-fold thresholds
        fold_of_row = np.full(len(X_dev), -1)
        for fold, (_, val_idx) in enumerate(cv.split(X_dev, y_dev, groups=groups), start=1):
            fold_of_row[val_idx] = fold
        fold_ids = fold_of_row[seen]
        threshold = choose_threshold(eval_cfg.get("threshold", 0.5), y_oof, p_oof, fold_ids)
        # F1 is the Kaggle metric: the out-of-fold F1 at the chosen threshold, and the all-ones floor to beat
        f1_scores = {"f1": f1_score(y_oof, (p_oof >= threshold).astype(int)),
                     "f1_floor": f1_score(y_oof, np.ones_like(y_oof)), "threshold": threshold}
        threshold_text = threshold_report(y_oof, p_oof, threshold, fold_ids)
        print("\n" + threshold_text)
        report += "\n\n" + threshold_text
        report += "\n\n" + oof_classification_report(y_oof, p_oof, threshold=threshold)
        report += "\n" + fairness_report(y_oof, p_oof, X_oof, group_col=group_col, threshold=threshold, task=task)
    else:
        report += "\n\n" + oof_regression_report(y_oof, p_oof)
        report += "\n\n" + fairness_report(y_oof, p_oof, X_oof, group_col=group_col, task=task)

    # Refit on the development rows (inside the training window), then the one assessment on the locked test set
    keep = recent_rows(dates_dev, window)
    pipeline.fit(X_dev[keep], y_dev[keep], **date_fit_params(pipeline, dates_dev[keep]))
    refit = f"Final model: {model_type} refit on {int(keep.sum())} development rows ({window_label})."
    features = str(n_features)                          # scoreboard: input columns, "50->36" when a selection step keeps 36
    if selection_enabled:
        try:
            all_features = pipeline.named_steps["prep"].get_feature_names_out()
            kept = pipeline.named_steps["select"].get_feature_names_out(all_features)
            refit += f"\nFeatures kept: {len(kept)} of {len(all_features)}: {', '.join(kept)}"
            features = f"{n_features}->{len(kept)}"
        except Exception as error:                      # names are a report extra: never lose a finished run for them
            refit += f"\nFeatures kept: names unavailable ({error})"
            features = f"{n_features}->?"
    report += "\n\n" + refit

    if len(X_lock):
        lock_report = holdout_report(task, pipeline, X_lock, y_lock, threshold=threshold or 0.5)
        print("\n" + lock_report.split("\n\n")[0])
        report += "\n\n" + lock_report

    row = {"run": run, "task": task, "data": config["data"]["train_path"], "model": model_type, "tuned": tuning_enabled,
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "imputer": imputer, "outliers": outliers, "features": features,
           "feature_selection": selection_label(pipeline.named_steps.get("select")),
           "recency_weights": recency, "train_window": f"{window}y" if window else "all",
           "params": str(model_cfg.get("params")), "tuned_params": str(study.best_params) if study else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "config_params": config_params, "floor": floor, **f1_scores,
           # regression: the other two graded metrics (CV mean; MAE in EUR, positive)
           **({"mae": -final_scores["neg_mean_absolute_error"].mean()} if "neg_mean_absolute_error" in final_scores else {}),
           **({"r2": final_scores["r2"].mean()} if "r2" in final_scores else {}),
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(results_cfg.get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["task"] == task) & (runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    same = same.assign(recency_weights=same["recency_weights"].fillna("off"),      # runs from before these options
                       train_window=same["train_window"].fillna("all"),
                       imputer=same["imputer"].fillna("?"),                       # not recorded in the earliest runs
                       outliers=same["outliers"].fillna("?"),
                       features=same["features"].map(features_text))
    # Classification also shows the out-of-fold F1 (Kaggle metric), its all-ones floor and the threshold used
    f1_columns = [c for c in ["f1", "f1_floor", "threshold"] if task == "classification" and c in same.columns]
    f1_columns += [c for c in ["mae", "r2"] if task == "regression" and c in same.columns]   # empty for old runs
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "features", "feature_selection", "encoder", "scaler", "imputer", "outliers",
               "recency_weights", "train_window", "mean", "std", "config_params", "floor"] + f1_columns]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs of this task on the same data and metric; best first)\n{board}")
    report += f"\n\nScoreboard:\n{board}\n"

    path = save_run(results_cfg.get("results_dir", "results"), f"{task}_{run}", config, report, task=task)
    print(f"\n{refit}\nFull report: {path}")

    # The model that predicts: same hyperparameters, refit on every labelled row in the training window (the
    # locked rows included)
    final = pipeline
    if config["test_set"].get("refit_on_all", True):
        keep = recent_rows(dates_full, window)
        final = clone(pipeline).fit(X_full[keep], y_full[keep], **date_fit_params(pipeline, dates_full[keep]))
    final.set_params(memory=None)
    return final, threshold


TASKS = ("classification", "regression")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the pipelines and write the prediction files.")
    parser.add_argument("--task", choices=[*TASKS, "both"], help="overrides `tasks:` in config.yaml")
    parser.add_argument("--train-years", type=float, metavar="YEARS",
                        help="overrides cv.max_train_years for both tasks: train only on the last YEARS years "
                             "(0 = all years, the expanding window)")
    return parser.parse_args()


def tasks_to_run(config: dict, choice: str = None) -> list:
    """The tasks to train: `--task` on the command line if given, otherwise `tasks:` in config.yaml (default both)."""
    if choice:
        return list(TASKS) if choice == "both" else [choice]
    tasks = config.get("tasks") or list(TASKS)
    tasks = [tasks] if isinstance(tasks, str) else list(tasks)
    unknown = [t for t in tasks if t not in TASKS]
    if unknown or not tasks:
        raise ValueError(f"config.yaml `tasks` must list classification and/or regression, got {tasks}")
    return [t for t in TASKS if t in tasks]                              # classification always first


def load_saved(models_dir: str, task: str):
    """The model saved by an earlier run, for a task not trained in this run (None if there is none)."""
    path = os.path.join(models_dir, "classifier.joblib" if task == "classification" else "regressor.joblib")
    if not os.path.exists(path):
        return None
    if task == "regression":
        return joblib.load(path), None
    with open(os.path.join(models_dir, "threshold.json")) as f:
        return joblib.load(path), json.load(f)["threshold"]


def main():
    config = load_config()
    args = parse_args()
    if args.train_years is not None:
        config["cv"]["max_train_years"] = args.train_years or None
    tasks = tasks_to_run(config, args.task)
    print(f"Tasks trained in this run: {', '.join(tasks)}")
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_cfg, split_cfg, out_cfg = config["data"], config["test_set"], config.get("output", {})
    target_clf, target_reg, date_col = data_cfg["target_clf"], data_cfg["target_reg"], data_cfg["date_column"]

    # 1. Load, clean, features. Rows are removed from the labelled training file only.
    df_raw, df_test_raw, clients = load_data(data_cfg["train_path"], data_cfg["test_path"], data_cfg["clients_path"])
    df_train = prepare_dataset(df_raw, clients, config, training=True)
    X, y, extras = split_features_target(df_train, data_cfg)
    for task in tasks:                                                           # each task has its own feature list
        check_feature_columns(X, task_preprocessing(config["preprocessing"], task))

    # 2. From here on, every decision uses the development set only; the latest rows stay locked.
    X_dev, X_lock, y_dev, y_lock, extras_dev, _ = split_trainval_test(
        X, y, extras, date_column=date_col, test_size=split_cfg["size"], buffer_days=split_cfg["buffer_days"])

    # Regression learns only from customers who returned (and have a recorded spend)
    reg_dev, reg_lock, reg_all = (regression_mask(t, data_cfg) for t in (y_dev, y_lock, y))

    models_dir = out_cfg.get("models_dir", "models")
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")       # deleted at the end of the run
    try:
        if "classification" in tasks:
            clf_pipe, threshold = run_task(
                "classification",
                dev=(X_dev, y_dev[target_clf], extras_dev[date_col]),
                lock=(X_lock, y_lock[target_clf]),
                full=(X, y[target_clf], extras[date_col]),
                config=config, run=run, cache_dir=cache_dir)
        if "regression" in tasks:
            reg_pipe, _ = run_task(
                "regression",
                dev=(X_dev.loc[reg_dev], y_dev.loc[reg_dev, target_reg], extras_dev.loc[reg_dev, date_col]),
                lock=(X_lock.loc[reg_lock], y_lock.loc[reg_lock, target_reg]),
                full=(X.loc[reg_all], y.loc[reg_all, target_reg], extras.loc[reg_all, date_col]),
                config=config, run=run, cache_dir=cache_dir)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    # 3. Save the fitted pipelines of the tasks trained now: predicting never retrains
    os.makedirs(models_dir, exist_ok=True)
    if "classification" in tasks:
        joblib.dump(clf_pipe, os.path.join(models_dir, "classifier.joblib"))
        with open(os.path.join(models_dir, "threshold.json"), "w") as f:
            json.dump({"threshold": threshold}, f)
    if "regression" in tasks:
        joblib.dump(reg_pipe, os.path.join(models_dir, "regressor.joblib"))

    # A task not trained now: its saved model from an earlier run completes the prediction files
    for task in TASKS:
        if task in tasks:
            continue
        saved = load_saved(models_dir, task)
        if saved is None:
            print(f"\nNo saved {task} model in {models_dir}/: prediction files not written. "
                  f"Run `python main.py --task both` once to write them.")
            return
        print(f"\nUsing the saved {task} model from {models_dir}/ (not retrained in this run)")
        if task == "classification":
            clf_pipe, threshold = saved
        else:
            reg_pipe, _ = saved

    # 4. Predict the Kaggle test file (no row is ever dropped) and write the submission files
    df_test = prepare_dataset(df_test_raw, clients, config, training=False)
    X_kaggle, _, extras_kaggle = split_features_target(df_test, data_cfg)
    preds = save_submission(
        out_cfg.get("submission_path", "results/submission.csv"), extras_test=extras_kaggle,
        clf_proba=clf_pipe.predict_proba(X_kaggle)[:, 1], reg_pred=reg_pipe.predict(X_kaggle),
        data_config=data_cfg, threshold=threshold)
    print(f"\nSaved Kaggle submission to {out_cfg.get('submission_path', 'results/submission.csv')} "
          f"({len(preds)} rows, {int(preds[target_clf].sum())} predicted to return)")

    # 5. Explanations of the saved models (SHAP, LIME, permutation importance). They only read the models, so they
    #    change no result; `explain.enabled: false` in config.yaml skips them.
    if (config.get("explain") or {}).get("enabled", False):
        from src.explanation import run_explanations       # imported here: shap/lime load only when needed
        print("\nExplanations (permutation importance, SHAP, LIME) ...", flush=True)
        run_explanations(config)

    # 6. Open-Ended Analysis
    if set(tasks) == {"classification", "regression"}:
        from src.open_ended import run_open_ended

        print("\nRunning Open-Ended Analysis...")
        run_open_ended(run)


if __name__ == "__main__":
    main()