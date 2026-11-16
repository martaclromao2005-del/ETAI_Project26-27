"""
Evaluation on the development set: temporal (purged) or stratified k-fold cross-validation
of the whole pipeline on several metrics, out-of-fold predictions and reports, a subgroup
fairness check and a paired comparison of two models. The locked test set is never used here.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    fbeta_score,
    get_scorer,
    make_scorer,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_validate


class PurgedTimeSeriesSplit:
    """
    Expanding-window time-series splitter with a purge gap (`gap_days`).
    Assumes X and `dates` are sorted chronologically (as returned by `split_trainval_test`).
    Every training fold ends at least `gap_days` before its validation window begins so no
    training row's 90-day target window peeks into validation.
    """

    def __init__(self, n_splits: int = 5, gap_days: int = 90):
        self.n_splits = n_splits
        self.gap_days = gap_days

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("PurgedTimeSeriesSplit requires `groups` (aligned purchase_date Series).")

        dates = pd.to_datetime(groups).reset_index(drop=True)
        n_samples = len(dates)
        fold_size = n_samples // (self.n_splits + 1)
        if fold_size == 0:
            raise ValueError("Not enough rows for the requested number of temporal splits.")

        gap = pd.Timedelta(days=self.gap_days)

        for k in range(1, self.n_splits + 1):
            val_start_pos = k * fold_size
            val_end_pos = (k + 1) * fold_size if k < self.n_splits else n_samples

            val_start_date = dates.iloc[val_start_pos]
            val_end_date = dates.iloc[val_end_pos - 1]

            # Keep all purchases sharing boundary dates together so same-day rows never split
            val_mask = (dates >= val_start_date) & (dates <= val_end_date)
            train_mask = dates <= (val_start_date - gap)

            train_idx = np.flatnonzero(train_mask.values)
            val_idx = np.flatnonzero(val_mask.values)

            if len(train_idx) == 0 or len(val_idx) == 0:
                continue
            yield train_idx, val_idx


def build_cv_splitter(cv_config: dict):
    """Builds the CV splitter described by config.yaml's `cv` section."""
    cv_type = cv_config.get("type", "time_series")
    if cv_type == "time_series":
        return PurgedTimeSeriesSplit(
            n_splits=cv_config["n_splits"],
            gap_days=cv_config.get("gap_days", 90),
        )
    shuffle = cv_config.get("shuffle", True)
    return StratifiedKFold(
        n_splits=cv_config["n_splits"],
        shuffle=shuffle,
        random_state=cv_config.get("random_state") if shuffle else None,
    )


def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, `f1`,
    `neg_root_mean_squared_error`, `neg_mean_absolute_error`, `r2`, ...), plus `fbeta_<beta>`
    (e.g. `fbeta_2`: recall weighted twice as much as precision, two classes) and
    `fbeta_macro_<beta>`.
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_macro_"):
            scorers[name] = make_scorer(
                fbeta_score, beta=float(name.rsplit("_", 1)[1]), average="macro", zero_division=0
            )
        elif name.startswith("fbeta_"):
            scorers[name] = make_scorer(
                fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0
            )
        else:
            scorers[name] = get_scorer(name)
    return scorers


def report_proba(model, X) -> np.ndarray:
    """
    Probabilities in the shape the reports use: P(class 1) as one number per row when there
    are two classes (a threshold can be moved on it), the whole rows x classes matrix when
    there are more (the prediction is the most likely class).
    """
    proba = model.predict_proba(X)
    return proba[:, 1] if proba.shape[1] == 2 else proba


def cross_validate_pipeline(
    pipeline,
    X,
    y,
    cv,
    scorers: dict,
    selection_metric: str,
    groups=None,
    task: str = "classification",
    n_jobs: int = 1,
):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and
    scores it on that fold's validation part, on every metric in `scorers`.

    Returns (fold_scores, oof_preds, oof_mask):
      - fold_scores: one row per fold with the validation score of every metric, plus the
        train score and train-validation gap of `selection_metric`;
      - oof_preds: out-of-fold probabilities (classification) or predicted values (regression)
        for rows validated across the folds (NaN for early rows that only ever appear in train);
      - oof_mask: boolean array marking which rows received an out-of-fold prediction.
    """
    scores = cross_validate(
        pipeline, X, y, cv=cv, groups=groups, scoring=scorers,
        return_train_score=True, return_estimator=True, return_indices=True, n_jobs=n_jobs,
    )
    n_actual_splits = len(scores["test_score"] if "test_score" in scores else scores[f"test_{selection_metric}"])
    fold_scores = pd.DataFrame({"fold": range(1, n_actual_splits + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof_preds = None
    oof_mask = np.zeros(len(X), dtype=bool)
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        preds = report_proba(model, X.iloc[val_idx]) if task == "classification" else np.clip(model.predict(X.iloc[val_idx]), 0.0, None)
        if oof_preds is None:
            oof_preds = np.full((len(X),) + preds.shape[1:], np.nan, dtype=float)
        oof_preds[val_idx] = preds
        oof_mask[val_idx] = True

    return fold_scores, oof_preds, oof_mask


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold: 1 / (k - 1) for k-fold).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5, class_names: list = None) -> str:
    """
    Confusion matrix and classification report of the out-of-fold predictions, as text. Two
    classes: class 1 when P(1) >= `threshold`. More classes: the most likely class (no
    threshold). `class_names` (in label order) names the classes in the multiclass tables.
    """
    if oof_proba.ndim == 1:
        y_pred = (oof_proba >= threshold).astype(int)
        cm = pd.DataFrame(
            confusion_matrix(y_true, y_pred),
            index=["true 0", "true 1"],
            columns=["predicted 0", "predicted 1"],
        )
        return (
            f"Out-of-fold predictions, development set (threshold {threshold}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}"
        )

    classes = np.unique(y_true)
    names = list(class_names) if class_names else [str(c) for c in classes]
    y_pred = classes[oof_proba.argmax(axis=1)]
    cm = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=classes),
        index=[f"true {n}" for n in names],
        columns=[f"predicted {n}" for n in names],
    )
    return (
        f"Out-of-fold predictions, development set (most likely class):\n\n"
        f"{cm.to_string()}\n\n"
        f"{classification_report(y_true, y_pred, labels=classes, target_names=names, zero_division=0)}"
    )


def oof_regression_report(y_true, oof_pred) -> str:
    """Summary of out-of-fold regression errors (RMSE, MAE, R2) on returning customers."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(oof_pred, dtype=float), 0.0, None)
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    lines = [
        "Out-of-fold regression predictions, development set (returning customers):",
        "",
        f"  RMSE = {rmse:.2f} EUR",
        f"  MAE  = {mae:.2f} EUR",
        f"  R2   = {r2:.4f}",
        f"  Mean true spend = {y_true.mean():.2f} EUR   Mean predicted spend = {y_pred.mean():.2f} EUR",
    ]
    return "\n".join(lines)


def fairness_report(
    y_true,
    oof_preds,
    df_features: pd.DataFrame,
    group_col: str = "is_first_purchase",
    threshold: float = 0.5,
    task: str = "classification",
) -> str:
    """
    Subgroup error / fairness check across `group_col` (e.g. `is_first_purchase`,
    `commercial_zone`, or `country_or_region`) on the out-of-fold validation rows:
      - classification: false positive rate (share of non-returning customers predicted to return)
        and recall per group;
      - regression: RMSE and MAE per group.
    """
    df = pd.DataFrame({group_col: df_features[group_col].astype(object).fillna("unknown").values})
    df["y_true"] = np.asarray(y_true)

    if task == "classification":
        df["y_pred"] = (oof_preds >= threshold).astype(int)
        lines = [
            f"Subgroup fairness check by {group_col} (development set, out-of-fold, threshold={threshold})",
            "(FPR = share of non-returning purchases predicted to return; Recall = share of returners caught)",
            "",
        ]
        for group, g in df.groupby(group_col):
            negatives = g[g["y_true"] == 0]
            positives = g[g["y_true"] == 1]
            if len(negatives) == 0 or len(positives) == 0:
                continue
            fpr = (negatives["y_pred"] == 1).mean()
            rec = (positives["y_pred"] == 1).mean()
            lines.append(f"  {str(group):<20s} FPR = {fpr:.2f} (n0={len(negatives)})   Recall = {rec:.2f} (n1={len(positives)})")
        lines.append("")
        return "\n".join(lines)

    df["y_pred"] = np.clip(np.asarray(oof_preds, dtype=float), 0.0, None)
    lines = [
        f"Subgroup regression error check by {group_col} (development set, out-of-fold)",
        "",
    ]
    for group, g in df.groupby(group_col):
        if len(g) < 5:
            continue
        rmse = root_mean_squared_error(g["y_true"], g["y_pred"])
        mae = mean_absolute_error(g["y_true"], g["y_pred"])
        lines.append(f"  {str(group):<20s} RMSE = {rmse:8.2f}   MAE = {mae:8.2f}   (n={len(g)})")
    lines.append("")
    return "\n".join(lines)