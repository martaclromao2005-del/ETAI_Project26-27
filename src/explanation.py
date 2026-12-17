"""
Explanations of a fitted pipeline: which features drive it overall (permutation importance and
SHAP, `explain_global`) and why one person got their probability (SHAP and LIME, `explain_rows`).

Permutation importance and LIME work on the original columns (they call the whole pipeline);
SHAP works on the features as the model receives them, after preprocessing (and feature
selection, when it is switched on). With target encoding, every original column is still one feature.
"""
import os

import matplotlib
matplotlib.use("Agg")                                   # saves figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.base import clone
from sklearn.inspection import permutation_importance

import joblib
import yaml

from src.preprocessing import (
    prepare_dataset, split_features_target, regression_mask,
    split_trainval_test, task_preprocessing
)
from src.evaluate import build_cv_splitter
from src.model import date_fit_params

def input_columns(preprocessing_config: dict) -> list:
    """The original columns the pipeline uses: numeric, categorical and the missingness flags."""
    return (preprocessing_config["numeric_features"]
             + preprocessing_config["log_features"]
             + preprocessing_config["knn_features"]
             + preprocessing_config["categorical_features"]
             + preprocessing_config["binary_features"]
             + [f"{c}_was_missing" for c in preprocessing_config.get("missing_indicator_sources", [])])


def model_input(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """The rows as the model receives them (every step before the model applied), with readable names."""
    names = [name.split("__", 1)[-1] for name in pipeline[:-1].get_feature_names_out()]
    return pd.DataFrame(pipeline[:-1].transform(X), columns=names, index=X.index)


def permutation_importances(pipeline, X, y, cv, scoring: str, columns: list, dates,
                            n_repeats: int = 5, random_state=None) -> pd.DataFrame:
    """
    How much `scoring` drops when one original column is shuffled, measured on the validation
    rows of each fold by a copy of the pipeline fitted on that fold's training rows (on rows it
    trained on, it would measure what the model memorised). Mean and std over the folds.
    """
    drops = []
    for train_idx, val_idx in cv.split(X, y, groups=dates):
        fitted = clone(pipeline).fit(
            X.iloc[train_idx], y.iloc[train_idx],
            **date_fit_params(pipeline, dates.iloc[train_idx])
        )
        result = permutation_importance(fitted, X.iloc[val_idx][columns], y.iloc[val_idx], scoring=scoring,
                                        n_repeats=n_repeats, random_state=random_state)
        drops.append(result.importances_mean)
    drops = np.array(drops)
    return (pd.DataFrame({"importance": drops.mean(axis=0), "std": drops.std(axis=0, ddof=1)}, index=columns)
            .sort_values("importance", ascending=False))


def shap_explanation(pipeline, X, X_background, n_background: int = 100,
                     random_state=None, task: str = "classification") -> shap.Explanation:    
    """
    SHAP values of the probability of the positive class for the rows of `X`: per row, the
    base value (the average probability over the background rows) plus the contributions
    equals the model's probability. Tree models use TreeExplainer (exact and fast); other
    models use SHAP's model-agnostic explainer (slower).
    """
    Z = model_input(pipeline, X)
    background = model_input(pipeline, X_background.sample(min(n_background, len(X_background)),
                                                            random_state=random_state))
    model = pipeline[-1]
    if task == "classification":
        try:
            explanation = shap.TreeExplainer(model, data=background, model_output="probability")(Z)
        except Exception:
            explainer = shap.Explainer(
                lambda z: model.predict_proba(z)[:, 1],
                background.to_numpy(),
                feature_names=list(Z.columns),
                seed=random_state
            )
            explanation = explainer(Z.to_numpy())
    else:
        explanation = shap.TreeExplainer(model)(Z)
    if explanation.values.ndim == 3:                    # one set of values per class: keep the positive class
        explanation = explanation[:, :, 1]
    return explanation


def lime_explanations(pipeline, X_background, X_rows, preprocessing_config: dict, num_features: int = 5,
                      random_state=None) -> list:
    """
    One LIME explanation per row of `X_rows`, in the original columns: LIME samples people
    around the row (spread taken from `X_background`), asks the whole pipeline for their
    probabilities and fits a small weighted linear model. `num_features` is how many features
    that model may use. LIME can't sample gaps, so gaps are filled first (median, or the most
    frequent category).
    """
    columns = input_columns(preprocessing_config)
    categorical = preprocessing_config["categorical_features"]
    categories = {c: list(pd.Categorical(X_background[c].dropna()).categories) for c in categorical}

    def encode(X):                                      # LIME needs numbers: categories become codes
        out = X[columns].copy()
        for c in categorical:
            out[c] = out[c].fillna(X_background[c].mode()[0]).map({v: i for i, v in enumerate(categories[c])})
        return out.fillna(X_background[columns].median(numeric_only=True)).to_numpy(dtype=float)

    def predict_proba(rows):                            # codes back to categories, then the whole pipeline
        X = pd.DataFrame(rows, columns=columns)
        for c in categorical:
            X[c] = [categories[c][int(round(code))] for code in X[c]]
        return pipeline.predict_proba(X)

    explainer = LimeTabularExplainer(
        encode(X_background), feature_names=columns, class_names=["no", "yes"], mode="classification",
        categorical_features=[columns.index(c) for c in categorical],
        categorical_names={columns.index(c): categories[c] for c in categorical}, random_state=random_state)
    return [explainer.explain_instance(row, predict_proba, num_features=num_features) for row in encode(X_rows)]


def plot_rankings(table: pd.DataFrame, metric: str, path: str,
                  task: str = "classification") -> None:    
    """
    Saves the two global rankings side by side, in the same feature order: permutation importance
    (mean ± std over folds) and mean |SHAP|.
    """
    table = table.iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(11, 0.4 * len(table) + 1.6))
    left.barh(table.index, table["importance"].fillna(0), xerr=table["std"].fillna(0), color="#2a78d6")
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"drop in {metric} when the column is shuffled")
    left.set_title("Permutation importance: helps the model be right")
    right.barh(table.index, table["mean_abs_shap"].fillna(0), color="#eb6834")
    unit = "probability" if task == "classification" else "predicted spending (€)"
    right.set_xlabel(f"mean |SHAP| (change in {unit})")
    right.set_title("SHAP: moves the predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_person(row_id, probability: float, base_value: float, contributions: pd.Series, values: pd.Series,
                lime, path: str, max_features: int = 8) -> None:
    """
    Saves one person's SHAP contributions (red up, blue down) and LIME weights (green up, red down)
    side by side. `values` are the person's values, by feature, shown next to the SHAP names.
    """
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:max_features][::-1]
    top.index = [f"{name} = {values[name]}" for name in top.index]
    rules = pd.Series(dict(lime.as_list()))[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 0.45 * max(len(top), len(rules)) + 1.8))
    bars = left.barh(top.index, top.values, color=np.where(top.values > 0, "#d6336c", "#2a78d6"))
    left.bar_label(bars, fmt="%+.3f", padding=3)
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel("contribution to the probability")
    left.set_title(f"SHAP: average person {base_value:.2f} -> this person {probability:.2f}")
    bars = right.barh(rules.index, rules.values, color=np.where(rules.values > 0, "#2f9e44", "#e03131"))
    right.bar_label(bars, fmt="%+.3f", padding=3)
    right.axvline(0, color="grey", linewidth=0.8)
    right.set_xlabel("weight in LIME's local linear model")
    right.set_title(f"LIME: local model {lime.local_pred[0]:.2f}, fidelity R2 {lime.score:.2f}")
    for ax in (left, right):
        ax.margins(x=0.25)
    fig.suptitle(f"Row {row_id}: probability {probability:.2f}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def explain_global(pipeline, X, y, cv, config: dict, out_dir: str,
                   dates, task: str = "classification") -> str:
    """
    Saves the global explanations of the fitted pipeline to `out_dir` (permutation importance,
    SHAP bar and beeswarm plots, and both rankings side by side) and returns a report comparing
    the two rankings.
    """
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    os.makedirs(out_dir, exist_ok=True)
    preprocessing_config = task_preprocessing(config["preprocessing"], task)
    metric = config["evaluation"][task]["selection_metric"]

    importances = permutation_importances(
        pipeline, X, y, cv, metric,
        input_columns(preprocessing_config), dates,
        explain_config.get("n_repeats", 5), seed
    )
    sample = X.sample(min(explain_config.get("n_rows", 1000), len(X)), random_state=seed)
    explanation = shap_explanation(
        pipeline, sample, X,
        explain_config.get("n_background", 100), seed, task
    )
    mean_abs_shap = pd.Series(np.abs(explanation.values).mean(axis=0), index=explanation.feature_names)

    ax = importances["importance"][::-1].plot.barh(xerr=importances["std"][::-1], color="#2a78d6", figsize=(7, 4))
    ax.set_xlabel(f"drop in {metric} when the column is shuffled")
    ax.set_title("Permutation importance (validation rows of each fold)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "permutation_importance.png"), dpi=150)
    plt.close("all")
    for name, plot in [("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)]:
        plot(explanation, max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
        plt.close("all")

    table = importances.join(mean_abs_shap.rename("mean_abs_shap"), how="outer")
    table = table.sort_values("importance", ascending=False)
    plot_rankings(table, metric, os.path.join(out_dir, "rankings.png"), task)
    table.to_csv(os.path.join(out_dir, "rankings.csv"))
    unit = "probability" if task == "classification" else "predicted spending"

    return ("\nGlobal explanations of the final model\n"
            f"Permutation importance: drop in {metric} on the validation rows of each fold "
            "(original columns).\n"
            f"mean |SHAP|: average change in {unit}, on {len(sample)} development rows "
            "(features the model receives).\n"
            + table.to_string(float_format=lambda v: f"{v:.4f}", na_rep="")
            + f"\nPlots: {out_dir} (rankings.png: both rankings side by side)\n")


def explain_rows(pipeline, X, rows: pd.DataFrame, config: dict, out_dir: str,
                 task: str = "classification") -> str:
    """
    Explains each row with SHAP waterfall and, for classification,
    LIME explanations and a side-by-side comparison.
    """
    if rows.empty:
        return ""

    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    os.makedirs(out_dir, exist_ok=True)

    explanation = shap_explanation(
        pipeline, rows, X, explain_config.get("n_background", 100), seed, task
    )

    predictions = (pipeline.predict_proba(rows)[:, 1] if task == "classification"
                   else pipeline.predict(rows))

    # LIME only for classification
    if task == "classification":
        preprocessing_config = task_preprocessing(config["preprocessing"], task)
        limes = lime_explanations(
            pipeline, X, rows, preprocessing_config,
            explain_config.get("lime_num_features", 5), seed
        )

    report = "\nLocal explanations\n"

    for i, row_id in enumerate(rows.index):
        person = explanation[i]

        # Show original values in SHAP plots
        person.data = np.array([
            rows.iloc[i].get(name, value)
            for name, value in zip(person.feature_names, person.data)
        ], dtype=object)

        shap.plots.waterfall(person, max_display=10, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_waterfall_{row_id}.png"), dpi=150)
        plt.close("all")

        contributions = pd.Series(explanation.values[i], index=explanation.feature_names)
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]

        base_value = float(np.asarray(explanation.base_values[i]).item())

        report += (f"\nRow {row_id}: prediction {predictions[i]:.3f}\n"
                   f"  SHAP (base {base_value:.3f} "
                   "+ contributions = prediction):\n"
                   + "".join(f"    {name:<30s} {value:+.3f}\n" for name, value in top.items()))

        # LIME plots and report only for classification
        if task == "classification":
            lime = limes[i]

            lime.as_pyplot_figure()
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"lime_{row_id}.png"), dpi=150)
            plt.close("all")

            plot_person(
                row_id, predictions[i], base_value, contributions,
                pd.Series(person.data, index=person.feature_names),
                lime, os.path.join(out_dir, f"person_{row_id}.png")
            )

            report += (f"  LIME (local linear model, fidelity R2 {lime.score:.2f}):\n"
                       + "".join(f"    {rule:<30s} {weight:+.3f}\n"
                                 for rule, weight in lime.as_list()))

    return report + f"\nPlots: {out_dir}\n"


def run_explanations(config: dict) -> None:
    """
    Global and individual explanations of both saved models (models_dir, written by main.py), computed on the
    development rows; the locked test set stays out. Settings come from the `explain` section of config.yaml.
    Reading the saved models is all this does to them: permutation importance refits copies on the CV folds, so
    no saved model, score or prediction changes. Plots and rankings go to explain.output_dir.
    """
    data_cfg, explain_cfg = config["data"], config["explain"]
    models_dir = config.get("output", {}).get("models_dir", "models")
    out_root = explain_cfg.get("output_dir", "results/shap")
    seed, n_local = explain_cfg.get("random_state"), explain_cfg.get("local_sample", 200)

    clf_pipe = joblib.load(os.path.join(models_dir, "classifier.joblib"))
    reg_pipe = joblib.load(os.path.join(models_dir, "regressor.joblib"))

    # Same cleaning and the same development / locked split as main.py
    df = prepare_dataset(pd.read_csv(data_cfg["train_path"]), pd.read_csv(data_cfg["clients_path"]),
                         config, training=True)
    X, y, extras = split_features_target(df, data_cfg)
    X_dev, _, y_dev, _, extras_dev, _ = split_trainval_test(
        X, y, extras, data_cfg["date_column"], config["test_set"]["size"], config["test_set"]["buffer_days"])
    reg_mask = regression_mask(y_dev, data_cfg)

    # Classification: global, then the two customers with the lowest and highest probability in a sample
    print("\nCLASSIFICATION", flush=True)
    print(explain_global(clf_pipe, X_dev, y_dev[data_cfg["target_clf"]],
                         build_cv_splitter(config["cv"], task="classification"), config,
                         os.path.join(out_root, "classification"), extras_dev[data_cfg["date_column"]],
                         task="classification"), flush=True)
    sample = X_dev.sample(min(n_local, len(X_dev)), random_state=seed)
    probs = clf_pipe.predict_proba(sample)[:, 1]
    rows = sample.iloc[[int(np.argmin(probs)), int(np.argmax(probs))]]
    print(explain_rows(clf_pipe, X_dev, rows, config, os.path.join(out_root, "classification", "local"),
                       task="classification"), flush=True)

    # Regression: only the customers who returned (the rows the spend model learns from)
    X_reg = X_dev.loc[reg_mask]
    y_reg = y_dev.loc[reg_mask, data_cfg["target_reg"]]
    dates_reg = extras_dev.loc[reg_mask, data_cfg["date_column"]]
    print("\nREGRESSION", flush=True)
    print(explain_global(reg_pipe, X_reg, y_reg, build_cv_splitter(config["cv"], task="regression"), config,
                         os.path.join(out_root, "regression"), dates_reg, task="regression"), flush=True)
    sample = X_reg.sample(min(n_local, len(X_reg)), random_state=seed)
    preds = reg_pipe.predict(sample)
    rows = sample.iloc[[int(np.argmin(preds)), int(np.argmax(preds))]]
    print(explain_rows(reg_pipe, X_reg, rows, config, os.path.join(out_root, "regression", "local"),
                       task="regression"), flush=True)

    print(f"\nAll explanations saved to {out_root}/")


if __name__ == "__main__":
    # `python -m src.explanation` (from the project root): explains the saved models without retraining them
    with open("config.yaml", encoding="utf-8") as f:
        run_explanations(yaml.safe_load(f))
