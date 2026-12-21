"""
Hyperparameter tuning with Optuna, and nested cross-validation.

Tuning uses the development set only, and scores every candidate by cross-validation of the whole pipeline on
the same purged time-series folds, on the selection metric. The best trial's score is the maximum of many noisy
scores, so it is optimistic; the honest estimate of "tune, then refit" comes from `nested_cross_validate`.
"""
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from src.evaluate import _predict
from src.model import date_fit_params


def tune_pipeline(pipeline, X, y, cv, scorer, search_space: dict, n_trials: int, random_state: int,
                  groups=None, task: str = None, n_jobs: int = 1):
    """
    Runs an Optuna study (seeded TPE sampler) on (X, y). Each trial draws one value per entry of `search_space`
    (`type`: int / float / categorical; keys are Pipeline parameter names, e.g. `model__max_depth`), sets them on
    a fresh copy of `pipeline`, and returns its mean CV score over `cv` with `scorer` (the selection metric).
    `groups` are the purchase dates the time-series splitter needs. `task` is accepted so both tasks share one
    call signature; the scorer already knows what to predict.

    Returns (best_pipeline, study): an unfitted copy of `pipeline` with the best trial's hyperparameters, and
    the study with every trial (mean score and fold std).
    """
    def objective(trial):
        # One trial = one set of hyperparameters from the search space in config.yaml.
        params = {}
        for name, spec in search_space.items():
            # `log: true` samples on a log scale (useful for ranges like 0.001-0.3).
            if spec["type"] == "int":
                params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "float":
                params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "categorical":
                params[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                raise ValueError(f"Unknown search-space type for {name}: {spec['type']}. "
                                 "Options: int, float, categorical")
        # Fresh unfitted copy, so nothing leaks between trials.
        candidate = clone(pipeline).set_params(**params)

        # The whole pipeline is cross-validated, so preprocessing and selection are re-fitted in every fold.
        scores = cross_val_score(candidate, X, y, cv=cv, scoring=scorer, groups=groups, n_jobs=n_jobs,
                                 params=date_fit_params(candidate, groups))

        trial.set_user_attr("std", float(scores.std(ddof=1)))
        return scores.mean()

    # Maximise: regression uses the negative RMSE. The seeded TPE sampler makes the results repeatable.
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)

    return clone(pipeline).set_params(**study.best_params), study


def nested_cross_validate(pipeline, X, y, outer_cv, inner_cv, scorers: dict, selection_metric: str,
                          search_space: dict, n_trials: int, random_state: int, groups=None,
                          task: str = "classification", n_jobs: int = 1):
    """
    Honest estimate of the tuning procedure. For every outer fold: tune on the outer-training rows
    (`tune_pipeline` with `inner_cv`, on `selection_metric`), refit the best pipeline on them, and score it on
    the outer-validation rows, which took no part in the tuning.

    Returns (fold_scores, oof_preds, oof_mask), as `cross_validate_pipeline` does, with two extra kinds of
    columns in `fold_scores`: `inner_best` (the tuning score inside that fold) and the hyperparameters chosen.
    """
    groups = np.asarray(groups)    # purchase dates
    rows = []

    oof_preds = np.full(len(X), np.nan)

    for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X, y, groups), start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        # 1. Tune on the outer-training rows only (inner time-ordered folds).
        best_pipeline, study = tune_pipeline(pipeline, X_train, y_train, inner_cv, scorers[selection_metric],
                                             search_space, n_trials, random_state, groups=groups[train_idx],
                                             task=task, n_jobs=n_jobs)

        # 2. Refit the best settings on the outer-training rows.
        best_pipeline.fit(X_train, y_train, **date_fit_params(best_pipeline, groups[train_idx]))

        # 3. Score on the outer-validation rows, which tuning never saw (honest score).
        train_score = scorers[selection_metric](best_pipeline, X_train, y_train)
        val_scores = {name: scorer(best_pipeline, X_val, y_val) for name, scorer in scorers.items()}
        oof_preds[val_idx] = _predict(best_pipeline, X_val, task)

        # inner_best vs validation shows how optimistic the tuning score is.
        rows.append({"fold": fold, "train": train_score, "validation": val_scores[selection_metric],
                     "gap": train_score - val_scores[selection_metric], **val_scores,
                     "inner_best": study.best_value, **study.best_params})
    return pd.DataFrame(rows), oof_preds, ~np.isnan(oof_preds)


def tuning_report(study, nested_scores: pd.DataFrame, selection_metric: str, top: int = 5) -> str:
    """
    Best hyperparameters and top trials of the final study, plus the optimism check (mean tuning score vs mean
    honest score over the outer folds), as text.
    """
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))
    trials = trials.rename(columns={"number": "trial", "value": f"mean {selection_metric}"})
    # inner = tuning's own estimate, outer = honest score; the difference is the optimism.
    inner, outer = nested_scores["inner_best"].mean(), nested_scores["validation"].mean()
    lines = [
        f"Tuning on the whole development set ({len(study.trials)} Optuna trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:.3f}  (the maximum over all trials -- optimistic)",
        "",
        f"Top {top} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=False).head(top)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score inside the outer folds (inner_best) mean = {inner:.3f}",
        f"  honest score on the outer folds (validation)     mean = {outer:.3f}",
        f"  optimism = {inner - outer:+.3f}   -> report the honest one",
    ]
    return "\n".join(lines)