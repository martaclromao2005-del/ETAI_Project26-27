"""
Evaluation on the development set: purged time-series cross-validation of the whole pipeline on several
metrics, out-of-fold predictions and reports (classification and regression), a performance-by-group check,
a paired comparison of two models and the one-off report on the locked test set.
"""
import copy
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report, confusion_matrix, f1_score, fbeta_score,
    get_scorer, make_scorer, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.model import build_pipeline, date_fit_params
from src.preprocessing import _NUMERIC_IMPUTERS, task_preprocessing


class PurgedTimeSeriesSplit:
    """
    Expanding-window CV with a purge gap, driven by purchase dates (passed as `groups`).

    The rows are ordered by date and cut into `n_splits + 1` blocks of equal size. Fold i validates on block i
    (i = 1..n_splits) and trains on every row dated at least `gap_days` BEFORE that block starts: a training
    row's 90-day target window would otherwise reach into the validation period. The first block is only ever
    used for training, so the validation folds never cover the earliest rows (out-of-fold arrays need a mask).
    """

    def __init__(self, n_splits: int = 5, gap_days: int = 90):
        self.n_splits = n_splits
        self.gap_days = gap_days

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X=None, y=None, groups=None):
        if groups is None:
            raise ValueError("PurgedTimeSeriesSplit needs the purchase dates: pass them as `groups`.")
        dates = pd.to_datetime(np.asarray(groups)).to_numpy()
        n = len(dates)
        sorted_dates = np.sort(dates)
        block = n / (self.n_splits + 1)
        gap = np.timedelta64(self.gap_days, "D")

        for i in range(1, self.n_splits + 1):
            start = sorted_dates[int(round(block * i))]
            in_val = dates >= start
            if i < self.n_splits:
                in_val &= dates < sorted_dates[int(round(block * (i + 1)))]
            train_idx = np.flatnonzero(dates <= start - gap)
            val_idx = np.flatnonzero(in_val)
            if len(train_idx) == 0 or len(val_idx) == 0:
                raise ValueError(
                    f"Fold {i}: {len(train_idx)} training rows and {len(val_idx)} validation rows. "
                    f"Use fewer splits or a smaller gap_days (n_splits={self.n_splits}, gap_days={self.gap_days}).")
            yield train_idx, val_idx


def build_cv_splitter(cv_config: dict):
    """
    Splitter from config.yaml's `cv` section: "time_series" (default, needs `groups`=dates) or "stratified"
    (shuffled stratified k-fold, classification only).
    """
    kind = cv_config.get("type", "time_series")
    if kind == "time_series":
        return PurgedTimeSeriesSplit(cv_config["n_splits"], cv_config.get("gap_days", 90))
    if kind == "stratified":
        return StratifiedKFold(cv_config["n_splits"], shuffle=True, random_state=cv_config.get("random_state", 42))
    raise ValueError(f"Unknown cv type: {kind}. Options: time_series, stratified")


def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`roc_auc`, `neg_root_mean_squared_error`, ...), plus
    `fbeta_<beta>` (e.g. `fbeta_2`: recall weighted twice as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers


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
    scores = cross_validate(pipeline, X, y, cv=cv, groups=groups, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs,
                            params=date_fit_params(pipeline, groups))
    n_folds = len(scores["estimator"])
    fold_scores = pd.DataFrame({"fold": range(1, n_folds + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof_preds = np.full(len(X), np.nan)
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        oof_preds[val_idx] = _predict(model, X.iloc[val_idx], task)
    return fold_scores, oof_preds, ~np.isnan(oof_preds)


def cv_test_train_ratio(cv, X, groups=None) -> float:
    """Mean (validation rows / training rows) over the folds, the ratio `corrected_paired_test` needs."""
    return float(np.mean([len(v) / len(t) for t, v in cv.split(X, groups=groups)]))


def compare_numeric_imputers(config: dict, X, y, cv, scorers: dict, selection_metric: str, groups=None,
                             task: str = "classification", strategies: list = None) -> pd.DataFrame:
    """
    Cross-validates the whole pipeline once per `numeric_strategy` (everything else as in `config`; feature selection
    off, so only the imputer changes) and returns the mean and std of `selection_metric` over the folds and the time
    it took. The imputer is fitted on the training part of every fold, so nothing leaks from the validation rows.
    """
    rows = []
    for strategy in strategies or list(_NUMERIC_IMPUTERS):
        preprocessing = copy.deepcopy(task_preprocessing(config["preprocessing"], task))
        preprocessing["imputation"]["numeric_strategy"] = strategy
        pipeline = build_pipeline(preprocessing, config["model"][task], None, task)
        start = time.time()
        fold_scores, _, _ = cross_validate_pipeline(pipeline, X, y, cv, scorers, selection_metric,
                                                    groups=groups, task=task)
        rows.append({"numeric_strategy": strategy, f"mean {selection_metric}": fold_scores["validation"].mean(),
                     "std": fold_scores["validation"].std(ddof=1), "seconds": time.time() - start})
    return pd.DataFrame(rows)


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


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds. Folds share
    training rows, so their scores are correlated and the plain t-test is overconfident; the variance of the
    differences is inflated by `test_train_ratio` (use `cv_test_train_ratio`; 1 / (k - 1) for k-fold).
    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t,
            "p_value": float(2 * stats.t.sf(abs(t), df=k - 1))}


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
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def fold_thresholds(y_true, proba, fold_ids) -> list:
    """
    The best F1 threshold of EACH validation fold separately (`fold_ids` says which fold validated each row).
    If they are close, the threshold is stable; if they jump around, the F1 peak is mostly noise.
    """
    y_true, proba, fold_ids = np.asarray(y_true), np.asarray(proba), np.asarray(fold_ids)
    return [best_f1_threshold(y_true[fold_ids == f], proba[fold_ids == f]) for f in np.unique(fold_ids)]


def threshold_report(y_true, proba, threshold: float, fold_ids=None) -> str:
    """
    How good the chosen decision threshold is for F1 (the Kaggle metric), as text:
      - the all-ones floor: F1 when EVERY customer is predicted to return. With ~56% positives this is ~0.72,
        so a model is only useful if it beats it;
      - F1 at 0.50 and at the chosen threshold;
      - the share of customers predicted positive (close to 100% = the model is barely better than all-ones);
      - the best threshold of each fold (are they close? then the choice is stable).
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
    return "\n".join(lines)


def _regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
            "bias": float(np.mean(y_pred - y_true))}


def oof_regression_report(y_true, oof_pred, title: str = "Out-of-fold predictions, development set (customers who returned):") -> str:
    """RMSE, MAE, R2 and mean bias of the out-of-fold spend predictions (EUR), plus RMSE on the log1p scale."""
    y_true, oof_pred = np.asarray(y_true, float), np.asarray(oof_pred, float)
    m = _regression_metrics(y_true, oof_pred)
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
    df = pd.DataFrame({"group": X[group_col].astype(object).fillna("unknown").values,
                       "y": np.asarray(y_true), "pred": np.asarray(oof_pred)})
    lines = [f"Performance by {group_col} (development set, out-of-fold)", ""]
    for group, g in df.groupby("group"):
        if task == "classification":
            label = (g["pred"] >= threshold).astype(int)
            pos, neg = g[g["y"] == 1], g[g["y"] == 0]
            auc = roc_auc_score(g["y"], g["pred"]) if g["y"].nunique() == 2 else float("nan")
            recall = (label[g["y"] == 1] == 1).mean() if len(pos) else float("nan")
            fpr = (label[g["y"] == 0] == 1).mean() if len(neg) else float("nan")
            lines.append(f"  {str(group):<10s} n={len(g):<6d} base rate={g['y'].mean():.2f}  AUC={auc:.3f}  "
                         f"recall={recall:.2f}  FPR={fpr:.2f}")
        else:
            m = _regression_metrics(g["y"], g["pred"])
            lines.append(f"  {str(group):<10s} n={len(g):<6d} mean spend={g['y'].mean():.1f}  RMSE={m['RMSE']:.1f}  "
                         f"MAE={m['MAE']:.1f}  R2={m['R2']:.3f}  bias={m['bias']:+.1f}")
    return "\n".join(lines)


def holdout_report(task: str, pipeline, X, y, threshold: float = 0.5, title: str = "Locked test set") -> str:
    """
    The one-off assessment of a FITTED pipeline on the locked test set. For regression pass only the customers
    who actually returned (the rows `regression_mask` keeps), as the brief grades it.
    """
    if task == "classification":
        proba = pipeline.predict_proba(X)[:, 1]
        pred = (proba >= threshold).astype(int)
        head = (f"{title} ({len(y)} rows, threshold {threshold}): ROC AUC = {roc_auc_score(y, proba):.3f}  "
                f"average precision = {average_precision_score(y, proba):.3f}  F1 = {f1_score(y, pred):.3f}  "
                f"accuracy = {accuracy_score(y, pred):.3f}")
        return (head + "\n\n" + threshold_report(y, proba, threshold)
                + "\n\n" + oof_classification_report(y, proba, threshold, title="Confusion matrix and report"))
    pred = pipeline.predict(X)
    return oof_regression_report(y, pred, title=f"{title} ({len(y)} returning customers):")