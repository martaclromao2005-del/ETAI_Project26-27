"""
Evaluation on the development set: purged time-series cross-validation of the whole pipeline on several
metrics, out-of-fold predictions and reports (classification and regression), the decision threshold, a
performance-by-group check and the one-off report on the locked test set.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report, confusion_matrix, f1_score, get_scorer,
    mean_absolute_error, mean_squared_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import cross_validate

from src.model import date_fit_params


def _window(max_train_years) -> np.timedelta64:
    """Years -> days (365.25 per year). Example: 4 -> 1461 days."""
    return np.timedelta64(int(round(float(max_train_years) * 365.25)), "D")


def recent_rows(dates, max_train_years=None) -> np.ndarray:
    """
    True for the rows inside the training window: purchases less than `max_train_years` older than the newest
    one. None keeps every row (expanding window). Used for the refits, so the model that is saved learns from
    the same window the cross-validation scored.
    """
    dates = pd.to_datetime(np.asarray(dates)).to_numpy()
    if not max_train_years:
        return np.ones(len(dates), dtype=bool)
    return dates > dates.max() - _window(max_train_years)


def train_window(cv_config: dict, task: str = None):
    """`cv.max_train_years` from config.yaml: one value for both tasks, or {classification: .., regression: ..}."""
    value = (cv_config or {}).get("max_train_years")
    if isinstance(value, dict):
        value = value.get(task)
    return value or None


class PurgedTimeSeriesSplit:
    """
    Time-series CV with a purge gap, driven by purchase dates (passed as `groups`).

    The rows are ordered by date and cut into `n_splits + 1` blocks of equal size. Fold i validates on block i
    (i = 1..n_splits) and trains on the rows dated at least `gap_days` BEFORE that block starts: a training
    row's 90-day target window would otherwise reach into the validation period. The first block is only ever
    used for training, so the validation folds never cover the earliest rows (out-of-fold arrays need a mask).

    `max_train_years` = None: expanding window, every earlier row trains. A number: sliding window, only the
    last `max_train_years` before the gap train, so the training start moves forward with each fold. The
    validation blocks are the same either way, so the scores stay comparable.
    """

    def __init__(self, n_splits: int = 5, gap_days: int = 90, max_train_years=None):
        self.n_splits = n_splits
        self.gap_days = gap_days
        self.max_train_years = max_train_years

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X=None, y=None, groups=None):
        if groups is None:
            raise ValueError("PurgedTimeSeriesSplit needs the purchase dates: pass them as `groups`.")
        dates = pd.to_datetime(np.asarray(groups)).to_numpy()
        n = len(dates)
        sorted_dates = np.sort(dates)

        # 5 splits -> 6 blocks: block 0 only trains, blocks 1-5 validate.
        block = n / (self.n_splits + 1)
        gap = np.timedelta64(self.gap_days, "D")

        for i in range(1, self.n_splits + 1):
            # Validation block i, selected by date (one day is never split); the last block runs to the end.
            start = sorted_dates[int(round(block * i))]
            in_val = dates >= start
            if i < self.n_splits:
                in_val &= dates < sorted_dates[int(round(block * (i + 1)))]

            # Purge: training stops 90 days before validation, because each label looks 90 days ahead.
            train_end = start - gap
            in_train = dates <= train_end

            # Optional sliding window: drop training rows older than max_train_years (off in the final setup).
            if self.max_train_years:
                in_train &= dates > train_end - _window(self.max_train_years)

            train_idx = np.flatnonzero(in_train)
            val_idx = np.flatnonzero(in_val)

            if len(train_idx) == 0 or len(val_idx) == 0:
                raise ValueError(
                    f"Fold {i}: {len(train_idx)} training rows and {len(val_idx)} validation rows. "
                    f"Use fewer splits or a smaller gap_days (n_splits={self.n_splits}, gap_days={self.gap_days}).")
            yield train_idx, val_idx


def build_cv_splitter(cv_config: dict, task: str = None):
    """
    Splitter from config.yaml's `cv` section: purged time-series folds (needs `groups` = purchase dates;
    expanding window, or sliding with `max_train_years`). Shuffled k-fold is not offered: it would validate on
    purchases older than the training rows, which leaks the future into training on this data.
    """
    kind = cv_config.get("type", "time_series")
    if kind != "time_series":
        raise ValueError(f"Unknown cv type: {kind}. Only time_series is supported (the data is ordered in time).")
    return PurgedTimeSeriesSplit(cv_config["n_splits"], cv_config.get("gap_days", 90), train_window(cv_config, task))


def build_scorers(metrics: list) -> dict:
    """{name: scorer} for scikit-learn metric names (`roc_auc`, `neg_root_mean_squared_error`, ...)."""
    return {name: get_scorer(name) for name in metrics}


def _predict(model, X, task: str) -> np.ndarray:
    """Probability of the positive class (classification) or the predicted value (regression)."""
    return model.predict_proba(X)[:, 1] if task == "classification" else model.predict(X)


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, groups=None,
                            task: str = "classification", n_jobs: int = 1):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and scores it on that
    fold's validation part, on every metric in `scorers`.

    Returns (fold_scores, oof_preds, oof_mask):
      - fold_scores: one row per fold with every validation metric, plus train score and train-validation gap
        of `selection_metric`;
      - oof_preds: out-of-fold prediction per row (probability or value), NaN where no fold validated the row;
      - oof_mask: True where `oof_preds` exists. Reports must use `[oof_mask]`.
    """
    # Keep train scores (overfitting gap) and each fold's model and rows (out-of-fold predictions).
    scores = cross_validate(pipeline, X, y, cv=cv, groups=groups, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs,
                            params=date_fit_params(pipeline, groups))
    n_folds = len(scores["estimator"])

    fold_scores = pd.DataFrame({"fold": range(1, n_folds + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]

    # Large positive gap = overfitting.
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    # Each validated row is predicted by the model that did not train on it (used for the threshold and reports).
    oof_preds = np.full(len(X), np.nan)
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        oof_preds[val_idx] = _predict(model, X.iloc[val_idx], task)
    return fold_scores, oof_preds, ~np.isnan(oof_preds)


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} purged time-series folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5,
                              title: str = "Out-of-fold predictions, development set") -> str:
    """Confusion matrix and classification report of the out-of-fold predictions, as text."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(oof_proba) >= threshold).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=[0, 1]), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    return (f"{title} (threshold {threshold}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")


THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)      # candidate decision thresholds


def best_f1_threshold(y_true, proba, grid=THRESHOLD_GRID) -> float:
    """The threshold of `grid` with the highest F1. Example: probabilities of a weak model -> often 0.30-0.45."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    # F1 at every threshold of the grid (0.05 ... 0.95).
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    # Ties go to the lowest threshold.
    return float(grid[int(np.argmax(scores))])


def fold_thresholds(y_true, proba, fold_ids) -> list:
    """
    The best F1 threshold of EACH validation fold separately (`fold_ids` says which fold validated each row).
    If they are close, the threshold is stable; if they jump around, the F1 peak is mostly noise.
    """
    y_true, proba, fold_ids = np.asarray(y_true), np.asarray(proba), np.asarray(fold_ids)
    return [best_f1_threshold(y_true[fold_ids == f], proba[fold_ids == f]) for f in np.unique(fold_ids)]


def honest_threshold_f1(y_true, proba, fold_ids) -> float:
    """
    The F1 with the threshold chosen honestly: each fold's rows are labelled with the median best threshold of the
    OTHER folds, so no fold is graded with a threshold it helped choose. Pooled over all rows, like the F1 at the
    chosen threshold, so the two numbers can be compared directly.
    """
    y_true, proba, fold_ids = np.asarray(y_true), np.asarray(proba), np.asarray(fold_ids)
    folds = np.unique(fold_ids)
    best = dict(zip(folds, fold_thresholds(y_true, proba, fold_ids)))
    pred = np.zeros(len(y_true), dtype=int)
    for f in folds:
        # Fold f uses the median threshold of the OTHER folds.
        others = np.median([best[g] for g in folds if g != f])
        rows = fold_ids == f
        pred[rows] = (proba[rows] >= others).astype(int)
    return float(f1_score(y_true, pred, zero_division=0))


def threshold_report(y_true, proba, threshold: float, fold_ids=None) -> str:
    """
    How good the chosen decision threshold is for F1 (the Kaggle metric), as text:
      - the all-ones floor: F1 when EVERY customer is predicted to return. With ~56% positives this is ~0.72,
        so a model is only useful if it beats it;
      - F1 at 0.50 and at the chosen threshold;
      - the share of customers predicted positive (close to 100% = the model is barely better than all-ones);
      - the best threshold of each fold (are they close? then the choice is stable);
      - the honest F1: the same folds chose the threshold and are graded with it, so the F1 at the chosen
        threshold is slightly optimistic; here each fold uses the threshold chosen on the other folds.
    """
    y_true, proba = np.asarray(y_true), np.asarray(proba)

    def f1_at(t):
        return f1_score(y_true, (proba >= t).astype(int), zero_division=0)

    lines = ["Decision threshold (F1 is the Kaggle metric)",
             f"  all-ones floor (everyone predicted to return): F1 = {f1_score(y_true, np.ones_like(y_true)):.3f}   "
             f"positive rate = {y_true.mean():.1%}",
             f"  threshold 0.50:  F1 = {f1_at(0.5):.3f}   predicted positive = {(proba >= 0.5).mean():.1%}",
             f"  threshold {threshold:.2f}:  F1 = {f1_at(threshold):.3f}   "
             f"predicted positive = {(proba >= threshold).mean():.1%}   <- used"]
    if fold_ids is not None:
        per_fold = fold_thresholds(y_true, proba, fold_ids)
        lines.append(f"  best threshold per fold: {', '.join(f'{t:.2f}' for t in per_fold)}   "
                     f"(median {np.median(per_fold):.2f}, pooled {best_f1_threshold(y_true, proba):.2f})")
        if len(per_fold) > 1:
            lines.append(f"  honest F1 (each fold's threshold chosen on the other folds): "
                         f"{honest_threshold_f1(y_true, proba, fold_ids):.3f}")
    return "\n".join(lines)


def _regression_metrics(y_true, y_pred) -> dict:
    """RMSE, MAE, R2 and bias (mean of prediction - truth; > 0 = over-predicts). R2 needs at least two rows."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
            "bias": float(np.mean(y_pred - y_true))}


def oof_regression_report(y_true, oof_pred, title: str = "Out-of-fold predictions, development set (customers who returned):") -> str:
    """RMSE, MAE, R2 and mean bias of the out-of-fold spend predictions (EUR), plus RMSE on the log1p scale."""
    y_true, oof_pred = np.asarray(y_true, float), np.asarray(oof_pred, float)
    m = _regression_metrics(y_true, oof_pred)
    # RMSE on the log1p scale measures relative errors (negatives clipped to 0).
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(np.clip(y_true, 0, None)), np.log1p(np.clip(oof_pred, 0, None)))))
    return "\n".join([
        title,
        f"  RMSE = {m['RMSE']:.2f}   MAE = {m['MAE']:.2f}   R2 = {m['R2']:.3f}",
        f"  mean bias (pred - true) = {m['bias']:+.2f}   RMSE on log1p scale = {rmsle:.3f}",
    ])


def fairness_report(y_true, oof_pred, X: pd.DataFrame, group_col: str = "is_first_purchase",
                    threshold: float = 0.5, task: str = "classification") -> str:
    """
    Performance by group of `group_col` on the out-of-fold predictions (the group can be any column of X, e.g.
    new vs returning customers). Classification: size, base rate, AUC, recall and false positive rate.
    Regression: size, mean spend, RMSE, MAE, R2 and bias. Rows with an unknown group are "unknown".
    """
    # The overall score can hide a weak group, so its showed the performance by group
    df = pd.DataFrame({"group": X[group_col].astype(object).fillna("unknown").values,
                       "y": np.asarray(y_true), "pred": np.asarray(oof_pred)})
    lines = [f"Performance by {group_col} (development set, out-of-fold)", ""]

    for group, g in df.groupby("group"):
        if task == "classification":
            label = (g["pred"] >= threshold).astype(int)
            pos, neg = g[g["y"] == 1], g[g["y"] == 0]
            # AUC needs both classes in the group (0.5 = guessing).
            auc = roc_auc_score(g["y"], g["pred"]) if g["y"].nunique() == 2 else float("nan")

            # Recall: returners found. FPR: non-returners wrongly predicted to return (both depend on the threshold).
            recall = (label[g["y"] == 1] == 1).mean() if len(pos) else float("nan")
            fpr = (label[g["y"] == 0] == 1).mean() if len(neg) else float("nan")

            lines.append(f"  {str(group):<10s} n={len(g):<6d} base rate={g['y'].mean():.2f}  AUC={auc:.3f}  "
                         f"recall={recall:.2f}  FPR={fpr:.2f}")
        else:
            # bias < 0 = under-predicts the group's spend.
            m = _regression_metrics(g["y"], g["pred"])
            lines.append(f"  {str(group):<10s} n={len(g):<6d} mean spend={g['y'].mean():.1f}  RMSE={m['RMSE']:.1f}  "
                         f"MAE={m['MAE']:.1f}  R2={m['R2']:.3f}  bias={m['bias']:+.1f}")
    return "\n".join(lines)


def holdout_report(task: str, pipeline, X, y, threshold: float = 0.5, title: str = "Locked test set") -> str:
    """
    The one-off assessment of a FITTED pipeline on the locked test set. For regression pass only the customers
    who actually returned (the rows `regression_mask` keeps), as the brief grades it.
    """
    # Run once at the end: the locked rows were never used to fit, tune or choose.
    if task == "classification":
        proba = pipeline.predict_proba(X)[:, 1]         # probability of returning
        pred = (proba >= threshold).astype(int)         # threshold chosen on the development set
        head = (f"{title} ({len(y)} rows, threshold {threshold}): ROC AUC = {roc_auc_score(y, proba):.3f}  "
                f"average precision = {average_precision_score(y, proba):.3f}  F1 = {f1_score(y, pred):.3f}  "
                f"accuracy = {accuracy_score(y, pred):.3f}")
        return (head + "\n\n" + threshold_report(y, proba, threshold)
                + "\n\n" + oof_classification_report(y, proba, threshold, title="Confusion matrix and report"))
    pred = pipeline.predict(X)
    return oof_regression_report(y, pred, title=f"{title} ({len(y)} returning customers):")