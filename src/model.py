"""
Model construction for both tasks: the model alone (`build_model`), the feature-selection step (`build_selector`:
one of five methods, `VoteSelector` among them) and preprocessing + selection + model as one estimator
(`build_pipeline`).
"""
import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_selection import (RFE, SelectFromModel, SelectKBest, SelectorMixin, f_classif, f_regression,
                                       mutual_info_classif, mutual_info_regression)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.preprocessing import build_preprocessor

# The F-test selector (kbest_f) warns when a column is constant: in the earliest tuning fold (about 45 rows) many
# columns have one value, their F score is undefined (0 / 0) and SelectKBest ranks them last. Expected and harmless,
# so only these two messages from scikit-learn's feature selection are hidden; every other warning still shows.
warnings.filterwarnings("ignore", message=r"Features .* are constant", category=UserWarning,
                        module=r"sklearn\.feature_selection")
warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning,
                        module=r"sklearn\.feature_selection")


# --------------------------------------------------------------------------------------------------------------
# Model factories
# --------------------------------------------------------------------------------------------------------------
def adaboost(task: str = "classification", max_depth: int = 1, **params):
    """
    AdaBoost over decision trees of depth `max_depth` (1 = stumps); `params` go to AdaBoost. The trees' depth is
    tuned as `model__estimator__max_depth` (`model__regressor__estimator__max_depth` for regression).
    """
    if task == "classification":
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)
    return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=max_depth), **params)


def oblique_random_forest(task: str = "classification", n_estimators: int = 100, n_components: int = 10,
                          density="auto", random_state=None, n_jobs=None, **tree_params):
    """
    A forest of oblique trees: each tree is fit on a bootstrap sample of `n_components` random sparse linear
    combinations of the features (a new set per tree), so its splits are hyperplanes. `tree_params` go to every
    tree (`max_features` defaults to "sqrt").
    """
    # Each split sees a random subset of the projected columns, so the trees differ (as in a random forest).
    tree_params.setdefault("max_features", "sqrt")
    tree_cls, bag_cls = ((DecisionTreeClassifier, BaggingClassifier) if task == "classification"
                         else (DecisionTreeRegressor, BaggingRegressor))

    oblique_tree = Pipeline([("project", SparseRandomProjection(n_components=n_components, density=density)),
                             ("tree", tree_cls(**tree_params))])

    # Bagging: n_estimators trees, each on a bootstrap sample with its own projection; predictions are averaged.
    return bag_cls(estimator=oblique_tree, n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs)


# Third-party boosters are imported only when asked for, so the pipeline runs without them installed.
def _xgboost(task, **params):
    from xgboost import XGBClassifier, XGBRegressor
    return (XGBClassifier if task == "classification" else XGBRegressor)(**params)


def _lightgbm(task, **params):
    from lightgbm import LGBMClassifier, LGBMRegressor
    return (LGBMClassifier if task == "classification" else LGBMRegressor)(**params)


def _catboost(task, **params):
    from catboost import CatBoostClassifier, CatBoostRegressor
    params.setdefault("verbose", 0)
    params.setdefault("allow_writing_files", False)     # no catboost_info/ folder with training logs
    return (CatBoostClassifier if task == "classification" else CatBoostRegressor)(**params)


# config.yaml `model.<task>.type` -> the function that builds the model.
_MODELS = {
    "classification": {
        "dummy": DummyClassifier,
        "logistic_regression": LogisticRegression,
        "naive_bayes": GaussianNB,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "oblique_random_forest": lambda **p: oblique_random_forest("classification", **p),
        "adaboost": lambda **p: adaboost("classification", **p),
        "gradient_boosting": GradientBoostingClassifier,
        "hist_gradient_boosting": HistGradientBoostingClassifier,
        "xgboost": lambda **p: _xgboost("classification", **p),
        "lightgbm": lambda **p: _lightgbm("classification", **p),
        "catboost": lambda **p: _catboost("classification", **p),
    },
    "regression": {
        "dummy": DummyRegressor,
        "ridge": Ridge,
        "decision_tree": DecisionTreeRegressor,
        "random_forest": RandomForestRegressor,
        "oblique_random_forest": lambda **p: oblique_random_forest("regression", **p),
        "adaboost": lambda **p: adaboost("regression", **p),
        "gradient_boosting": GradientBoostingRegressor,
        "hist_gradient_boosting": HistGradientBoostingRegressor,
        "xgboost": lambda **p: _xgboost("regression", **p),
        "lightgbm": lambda **p: _lightgbm("regression", **p),
        "catboost": lambda **p: _catboost("regression", **p),
    },
}


def _log1p_nonneg(y):
    """log(1 + spend), negative values clipped to 0."""
    return np.log1p(np.clip(y, 0, None))


def _expm1_nonneg(y):
    """Inverse of log1p; predictions below 0 EUR are impossible, so they are clipped to 0."""
    return np.clip(np.expm1(y), 0, None)


def build_model(model_config: dict, task: str = "classification"):
    """
    Builds the model named by `model_config["type"]` with `model_config["params"]`. For regression with
    `log_target: true` the model is wrapped in a TransformedTargetRegressor (fit on log1p(spend), predicts in
    EUR). Its hyperparameters are then tuned as `model__regressor__<param>`.
    """
    options = _MODELS[task]
    model_type = model_config["type"]

    if model_type not in options:
        raise ValueError(f"Unknown {task} model type: {model_type}. Options: {list(options)}")

    model = options[model_type](**(model_config.get("params") or {}))

    # Off in the final setup: it predicts roughly the median and under-predicts large spenders.
    if task == "regression" and model_config.get("log_target", False):
        model = TransformedTargetRegressor(regressor=model, func=_log1p_nonneg, inverse_func=_expm1_nonneg)
    return model


# --------------------------------------------------------------------------------------------------------------
# Feature selection
# --------------------------------------------------------------------------------------------------------------
class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the features chosen by at least `min_votes` of three models, fitted on the training rows only: a random
    forest and gradient boosting vote for features with above-average importance, an L1-penalised linear model
    for features it doesn't shrink to zero. `task` picks classifiers or regressors; for regression the spend is
    log-transformed and standardised first, so a few huge customers don't decide the votes.
    """

    def __init__(self, min_votes: int = 2, random_state=None, task: str = "classification"):
        self.min_votes = min_votes
        self.random_state = random_state
        self.task = task

    def fit(self, X, y, sample_weight=None):
        """`sample_weight` (the recency weights, when they are on) is passed to all three voting models."""
        # Three different voters: forest and booster (non-linear), lasso (linear, sets useless columns to 0).
        if self.task == "classification":
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1)
            booster = GradientBoostingClassifier(random_state=self.random_state)
            lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear")
        else:
            # Skewed spend: log and standardise, so a few huge customers don't decide the votes.
            y = np.log1p(np.clip(np.asarray(y, dtype=float), 0, None))
            y = (y - y.mean()) / (y.std() + 1e-12)
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1)
            booster = GradientBoostingRegressor(random_state=self.random_state)
            lasso = Lasso(alpha=0.01)
        for voter in (forest, booster, lasso):
            voter.fit(X, y, sample_weight=sample_weight)

        # Votes per column (0-3): importance above average (forest, booster), coefficient not 0 (lasso).
        coef = np.ravel(lasso.coef_)
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(coef) > 1e-8))

        self.support_ = self.votes_ >= self.min_votes
        if not self.support_.any():                      # tiny training part: never leave the model with 0 features
            self.support_ = self.votes_ == self.votes_.max()

        self.n_features_in_ = len(self.support_)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _get_support_mask(self):
        # Used by scikit-learn to keep the selected columns.
        return self.support_


SELECTION_METHODS = ("vote", "kbest_f", "kbest_mutual_info", "rfe", "from_model")


def selection_method(selection_config: dict, task: str) -> str:
    """The method set in `feature_selection.method`: one name for both tasks, or one per task."""
    method = (selection_config or {}).get("method", "vote")
    if isinstance(method, dict):
        method = method.get(task, "vote")
    if method not in SELECTION_METHODS:
        raise ValueError(f"Unknown feature_selection.method: {method}. Options: {list(SELECTION_METHODS)}")
    return method


def build_selector(selection_config: dict, task: str = "classification"):
    """
    The feature-selection step chosen by `feature_selection.method` in config.yaml. Every method is fitted on the
    training rows only (it is a step of the Pipeline), on the preprocessed columns.
      vote               VoteSelector: keeps the columns with at least `min_votes` of 3 votes (combined)
      kbest_f            the `k` columns with the highest F statistic, each column alone (filter)
      kbest_mutual_info  the `k` columns with the highest mutual information, each column alone (filter)
      rfe                recursive feature elimination with a linear model down to `k` columns (wrapper)
      from_model         random-forest importance above `threshold` ("mean" or "median") (embedded)
    """
    method = selection_method(selection_config, task)

    # With tuning on, k is tuned (5-40); config.yaml's k is used only with tuning off.
    k = selection_config.get("k", 10)
    seed = selection_config.get("random_state")
    clf = task == "classification"
    if method == "vote":
        return VoteSelector(min_votes=selection_config.get("min_votes", 2), random_state=seed, task=task)
    if method == "kbest_f":
        # F statistic: each column judged alone.
        return SelectKBest(f_classif if clf else f_regression, k=k)
    if method == "kbest_mutual_info":
        # Mutual information: also non-linear relations, still one column at a time (seeded).
        return SelectKBest(partial(mutual_info_classif if clf else mutual_info_regression, random_state=seed), k=k)
    if method == "rfe":
        # RFE: fit, drop the smallest coefficient, refit, until k columns remain.
        return RFE(LogisticRegression(max_iter=2000) if clf else LinearRegression(), n_features_to_select=k)

    # from_model: keeps columns with random-forest importance above the mean (or median).
    forest = (RandomForestClassifier if clf else RandomForestRegressor)(
        n_estimators=200, min_samples_leaf=20, random_state=seed, n_jobs=-1)
    return SelectFromModel(forest, threshold=selection_config.get("threshold", "mean"))


def selection_label(selector) -> str:
    """Short description of a selection step for the printout and the scoreboard, e.g. "vote, min_votes 2"."""
    if selector is None:
        return "off"
    if isinstance(selector, VoteSelector):
        return f"vote, min_votes {selector.min_votes}"
    if isinstance(selector, SelectKBest):
        score = getattr(selector.score_func, "func", selector.score_func).__name__
        return f"{'kbest_mutual_info' if score.startswith('mutual_info') else 'kbest_f'}, k {selector.k}"
    if isinstance(selector, RFE):
        return f"rfe, k {selector.n_features_to_select}"
    return f"from_model, threshold {selector.threshold}"


# --------------------------------------------------------------------------------------------------------------
# Recency weights (optional) and the full pipeline
# --------------------------------------------------------------------------------------------------------------
def recency_weights(dates, half_life_years: float) -> np.ndarray:
    """
    One training weight per row: 1 for the newest purchase, 0.5 for one `half_life_years` older, 0.25 for two
    half-lives, and so on. They are rescaled to a mean of 1, so regularisation acts as strongly as without weights.
    """
    dates = pd.Series(pd.to_datetime(np.asarray(dates)))
    age_years = (dates.max() - dates).dt.days / 365.25
    # Example, half-life 4 years: today -> 1, 4 years old -> 0.5, 8 years old -> 0.25.
    weights = 0.5 ** (age_years / half_life_years)
    return (weights / weights.mean()).to_numpy()


class RecencyWeightedPipeline(Pipeline):
    """
    A Pipeline whose model, and feature-selection step if there is one, is trained with recency weights. `fit`
    needs the purchase date of every training row and computes the weights from those rows only, so each CV fold
    counts age from its own newest training row. Predicting is the same as in a normal Pipeline.
    """
    def __init__(self, steps, *, half_life_years=4, memory=None, verbose=False):
        super().__init__(steps, memory=memory, verbose=verbose)
        self.half_life_years = half_life_years

    def fit(self, X, y=None, purchase_dates=None):
        if purchase_dates is None:
            raise ValueError("Recency weights are on: fit needs purchase_dates (see date_fit_params).")
        weights = recency_weights(purchase_dates, self.half_life_years)
        params = {"model__sample_weight": weights}
        if isinstance(self.named_steps.get("select"), VoteSelector):    # the other selectors take no weights
            params["select__sample_weight"] = weights
        return super().fit(X, y, **params)


def date_fit_params(pipeline, dates) -> dict:
    """Extra arguments for `pipeline.fit`: the purchase dates if it uses recency weights, nothing otherwise."""
    return {"purchase_dates": np.asarray(dates)} if isinstance(pipeline, RecencyWeightedPipeline) else {}


def enabled_for(setting, task: str) -> bool:
    """A config switch written once for both tasks (true / false) or per task ({classification: .., regression: ..})."""
    if isinstance(setting, dict):
        return bool(setting.get(task, False))
    return bool(setting)


def value_for(setting, task: str):
    """A config value written once for both tasks (e.g. 50) or per task ({classification: 100, regression: 50})."""
    return setting.get(task) if isinstance(setting, dict) else setting


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict = None,
                   task: str = "classification", memory=None, recency_config: dict = None) -> Pipeline:
    """
    The estimator that is cross-validated, tuned and refit: preprocessing, feature selection (if
    `selection_config["enabled"]`, with the method in `selection_config["method"]`) and model as one Pipeline,
    so every learned step is re-fit on the training part of each fold. Step names address hyperparameters from
    outside (`model__max_depth`, `select__min_votes`, `select__k`). `memory` (a folder) caches the fitted
    preprocessing and selection steps.
    With `recency_config["enabled"]` the model is trained with recency weights (RecencyWeightedPipeline).
    """

    steps = [("prep", build_preprocessor(preprocessing_config, task=task))]
    if selection_config and enabled_for(selection_config.get("enabled", False), task):
        steps.append(("select", build_selector(selection_config, task)))
    steps.append(("model", build_model(model_config, task)))

    if recency_config and recency_config.get("enabled", False):
        if model_config["type"] == "oblique_random_forest":      # its trees sit in a Pipeline, which takes no weights
            raise ValueError("Recency weights don't work with oblique_random_forest: switch them off for this task.")
        return RecencyWeightedPipeline(steps, half_life_years=recency_config["half_life_years"], memory=memory)
    return Pipeline(steps, memory=memory)