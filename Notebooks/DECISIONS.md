
# Decisions

What we decided at each step, the alternatives we tested and the evidence. Numbers come from the run reports in
`results/`, the scoreboard `results/runs.csv`, the comparison of every option
(`results/grid_20261220.csv` and `results/grid_20261221.csv`) and the notebooks in `Notebooks/` (`EDA.ipynb`,
`Feature_Engineering.ipynb`, `feature_selection.ipynb`, `feature_selection_auto.ipynb`). Every setting named here lives in `config.yaml`.

The final models are CatBoost for classification and XGBoost with RFE for regression. Model selection was based on the nested cross-validation results from run `20261221_151544`, with tuning enabled. The final execution, `20261222_115412`, uses the selected hyperparameters with tuning disabled. The two evaluations are distinguished throughout this document.

---

## 1. Data exploration and cleaning

### Main insights from the EDA (`Notebooks/EDA.ipynb`)

- **Missing values carry information.** Most gaps in the history columns (`prior_mean_gap_days`,
  `prior_*_purchase_value`, `days_since_previous_purchase`) belong to customers with too few earlier purchases:
  603 of the 861 missing `days_since_previous_purchase` are first purchases. Rows with missing history return
  less often, so these gaps are not dropped: they become structural zeros, engineered scores and missingness flags.
- **First-time customers behave differently.** Only 33% of the 603 first purchases are followed by another purchase
  within 90 days, against 58% for customers with earlier purchases (training file).
- **Seasonality.** The repeat rate peaks in January, May and September and is lowest in March, July and
  November. This led to the `purchase_month` feature.
- **The spend target is very right-skewed,** with a long tail above €25,000. Isolation Forest and LOF flagged
  only a small group of unusual rows, and the high spenders look like real, commercially important customers, so
  rows are kept and only extreme values are capped inside the pipeline.
- **The money columns are almost duplicates** (`Total a Pagar`, `Total Bruto`, `Total Liquido`, `Total Imp_`,
  `Custo`: very high correlation and VIF), and the location columns all describe the same thing (Cramér's V).

### Cleaning rules

All cleaning rules are fixed rules: they learn nothing from the data. They are applied the same way to the
training file and the Kaggle file (`prepare_dataset` in `src/preprocessing.py`).

| Problem found | Decision | Evidence / count |
|---|---|---|
| Rows that are almost empty (≥ 70% of columns missing; only the targets are filled) | Dropped, training file only | 65 rows |
| Duplicate rows and repeated IDs | Checked and dropped if found | 0 found |
| Placeholder values of 1e9 in `prior_mean_purchase_value` and `spend_365d` | Set to missing (upper limit 10 million) | 16 and 15 values |
| Negative values in counts, gaps, spend and tenure | Set to missing | EDA |
| Values that break a logical order: `spend_180d` ≤ `spend_365d`, `spend_365d` ≤ `prior_total_spend`, `prior_min` ≤ `prior_mean` ≤ `prior_max` | The wrong value is set to missing (1-cent tolerance for rounding) | `spend_365d` > total history: 39 rows in train, 7 in Kaggle |
| Missing values that can be recalculated exactly | Recalculated: mean value = total ÷ count; mean gap and days since last purchase from tenure and count | Formulas in `repair_history_gaps` |
| Values that cannot exist yet: mean, minimum and maximum purchase value with no past purchase; std of purchase value with ≤ 1 past purchase; std of the gap between purchases with ≤ 2 (fewer than two gaps) | Set to 0, not imputed: a median would invent a history the customer does not have. `prior_mean_gap_days` is deliberately not filled (0 would mean "buys every day"); `purchase_rate` replaces it (section 2) | `fill_structural_gaps`, `diagnostics.structural_zero_fill` |
| Category labels with a repeated prefix ("Maybe Tomorrow Payment 7") | Kept only the code ("7") | 6 columns (`payment_type`, `salesperson`, `transport_method`, `document_series`, `postal_area`, `commercial_region`) |
| Numbers stored as text or float because of gaps | Converted to integers / dates | EDA |
| Column names in two languages | Renamed to one English convention | `column_mapping` |
| `random_noise` | Dropped: no relationship with either target | EDA, feature selection notebook |
| Empty, identifier or almost-constant columns (`customer_type`, `company_name`, `address`, `warehouse`, `commercial_zone`, `country_or_region`) and repeated location columns | Dropped | > 90% one value, or redundant |
| Customer table `clientes.csv` (optional) | Joined on `customer_id`, left join, so no purchase is lost or duplicated (a duplicated customer stops the run). `commercial_region` is not used: the 47 candidates use the purchase's own `postal_area` instead. `customer_since_year` is not used: tenure is already in the purchase row (`customer_tenure_days`). `street` is dropped (same information as the address) | 1,143 customers, one row each. `customer_since_year` is never later than the purchase year (0 of 6,534 rows), and the region does not change over time, so the table adds no future information |

Rows are never removed from the Kaggle file: every row needs a prediction.

---

## 2. Preprocessing and feature engineering

### Fixed-formula features (before the pipeline)

They use only the row itself, so they cannot leak information between rows (`add_engineered_features`).

| Feature | Formula | Why |
|---|---|---|
| `recency_score` | 90 / (90 + days since last purchase); 0 for a first purchase | Replaces the raw recency, which has no value for a first purchase. 90 days = 0.5 |
| `purchase_rate` | 90 / (90 + mean gap between purchases); 0 with fewer than 2 purchases | Replaces `prior_mean_gap_days`, where a fill of 0 would mean "buys every day" |
| `overdue_ratio` | Days since last purchase ÷ usual gap | A customer late compared with their own rhythm returns less often |
| `spend_per_year` | Past spend ÷ years as a customer | Spend level independent of tenure (regression) |
| `discount_rate`, `spend_per_detail` | Discount ÷ total, total ÷ number of lines | Basket shape |
| `purchase_month` | Month of the purchase | Seasonality (EDA) |
| `<col>_was_missing` | 1 when `days_since_previous_purchase`, `spend_365d` or `payment_type` was missing | Missingness is informative (EDA) |

Switching the raw recency and gap columns to `recency_score` / `purchase_rate` raised ROC AUC from 0.7839 to
0.7864 (regression unchanged), measured with an earlier feature set. It replaced an earlier option that filled them with a "very long gap" of 3,650
days (+0.0007, 2 of 5 folds).

### Steps inside the pipeline

Everything that learns from data is part of the scikit-learn pipeline (`build_preprocessor`), so it is fitted
again on the training part of every fold and never sees validation rows.

| Step | Choice | Why | Tested? |
|---|---|---|---|
| Extreme values | Winsorising at the 1st and 99th percentile of the training rows | Keeps every customer (high spenders are real) but limits the pull of a few extreme values | Compared with no capping (earlier feature set): no clear difference |
| Skewed money columns | `log1p` before scaling (`log_features`) | Shipping, discounts and purchase values are strongly right-skewed | Chosen from the EDA |
| Scaling | `RobustScaler` (median and IQR) | Not pulled by outliers; matters for the linear models and the KNN imputer, not for trees | Compared with none / standard / min-max (earlier feature set): no difference for the tree models |
| Numeric gaps | Median | Simple and robust | Compared with mean, KNN, iterative and random-forest imputation (earlier feature set): none better in ≥ 4/5 folds for CatBoost or HGB |
| Spend columns' gaps | KNN imputation, 5 neighbours (`knn_features`) | A missing spend is filled from customers with similar purchase history | Chosen from the EDA |
| Column with no value in a fold | Filled with 0 (`keep_empty_features`) | In the earliest tuning fold `overdue_ratio` is empty; every fold keeps the same columns | Scores unchanged |
| Categorical gaps | Own category "missing" | Missingness is informative | - |
| Categories | Target encoding with 5 internal folds | High cardinality (`transport_method` about 80 levels); one-hot would add dozens of sparse columns. Internal folds stop a row from seeing its own label | Compared with one-hot, ordinal and count encoding (earlier feature set): target was best for CatBoost |

The comparisons of these steps were run on an earlier feature set, with CatBoost / HGB and the
two closest models of each task; they were not repeated with the 47 candidates and the selection step.

Order of the steps for each group of columns (`build_preprocessor`):

| Columns | Steps |
|---|---|
| Numeric | Winsorise → scale → impute (median) |
| Skewed money / count columns (`log_features`) | Winsorise → log1p → scale → impute (median) |
| Spend columns (`knn_features`) | Log1p → winsorise → scale → KNN impute: the neighbours are found on comparable, scaled values |
| Categorical | Impute ("missing" is a category) → target encode |
| Missingness flags | Created before imputation, so they still show where the gaps were |

Scaling comes before imputation so that the KNN imputer measures distances on comparable scales.

**What winsorising does.** Instead of removing extreme values, each numeric column is capped at limits learned from
the training rows: values above the 99th percentile are replaced by the 99th percentile, values below the 1st by
the 1st. The row stays in the data; only the extreme number is pulled in. For example, on the development rows:

| Column | Median | 99th percentile (cap) | Largest value | Rows capped |
|---|---|---|---|---|
| `spend_90d` | €149 | €9,951 | €18,641 | 54 of 5,312 |
| `prior_mean_purchase_value` | €616 | €3,792 | €6,685 | 54 of 5,312 |
| `line_discount` | €8 | €1,230 | €4,103 | 54 of 5,312 |
| `prior_purchase_count` | 9 | 209 | 262 | 54 of 5,312 |

The 1st percentile of these columns is 0, so in practice only the top 1% is capped.

- **Why capping and not removing:** Isolation Forest and LOF in the EDA showed that the extreme rows are real,
  high-value customers, not errors, and every Kaggle row and new purchase needs a prediction, so no row can be
  dropped.
- **No leakage:** the limits are learned in `fit` on the training rows of each fold only (`Winsorizer` in
  `src/preprocessing.py`); validation, locked-test and Kaggle rows are clipped to those same limits.
- **Only the inputs are capped, never the target:** the large spends the regression model must predict are kept.
- **Effect on the final models:** small. Tree models (CatBoost and XGBoost) split on feature values, and capping
  mainly changes extreme observations. It matters more for linear models and for the distances of the KNN
  imputer, where one extreme value could dominate.

### Feature selection

Both tasks start from the same **47 candidate features** (every raw and
engineered column known at purchase time, `preprocessing` in `config.yaml`) plus the 3 missingness flags. A
selection step **inside the pipeline** can then choose the columns; it is switched on only where it passes the rule
below (regression, not classification). Because it is a pipeline step, it is fitted again on the training rows of
every fold and never sees the validation rows; its size (`k`) is tuned together with the model during the tuning experiments.

The five methods of the course are implemented (`feature_selection.method`, `build_selector` in `src/model.py`):

| Method | Type | What it keeps |
|---|---|---|
| `kbest_f` | Filter | The `k` columns with the highest F statistic, each column on its own |
| `kbest_mutual_info` | Filter | The `k` columns with the highest mutual information |
| `rfe` | Wrapper | Recursive feature elimination with a linear model, down to `k` columns |
| `from_model` | Embedded | Random-forest importance above the mean or median |
| `vote` | Combined | Columns chosen by at least `min_votes` of a random forest, gradient boosting and an L1 model |

`Notebooks/feature_selection.ipynb` and `Notebooks/feature_selection_auto.ipynb` compare them with `k = 10`. The choice was made with every
method tuned (nested CV, `k` from 5 to 40), on the original final-model candidates and the two closest models of each task
(`results/grid_20261220.csv`). "Folds better" compares with the same model and all 50 transformed columns, no selection.

**Classification - original comparison (ROC AUC, nested CV):**

| Method | CatBoost | Columns kept | Oblique RF | Random Forest |
|---|---|---|---|---|
| None (all 50) | 0.7861 | 50 | **0.7878** | 0.7856 |
| kbest_f | 0.7859 (2/5) | 32 | 0.7885 (3/5) | 0.7856 (2/5) |
| kbest_mutual_info | 0.7854 (2/5) | 38 | 0.7829 (1/5) | 0.7849 (1/5) |
| from_model | 0.7851 (3/5) | 14 | 0.7863 (3/5) | 0.7846 (3/5) |
| rfe | 0.7810 (3/5) | 40 | 0.7839 (1/5) | 0.7783 (1/5) |
| vote | 0.7801 (3/5) | – | 0.7846 (2/5) | 0.7848 (2/5) |

The rule for switching a method on: it must beat "no selection" with the same model on the mean **and** in at
least 4 of the 5 folds (counting folds alone would ignore how large each difference is). The model is then chosen by
the best mean. `Notebooks/feature_selection_auto.ipynb` applies this rule to the original comparison.

For classification, no method passes the rule in the original comparison, for any of the three models, so
**selection is off**. The closest is `kbest_f` with the oblique random forest (0.7885 vs 0.7878), better in only
3 of 5 folds: a tie, not a gain. With the fixed `k = 10` of the notebooks no method passes either.

CatBoost also performed better without feature selection (0.7861 vs 0.7859 with `kbest_f`). After expanding its
hyperparameter search to 100 trials, CatBoost without selection achieved a nested-CV ROC AUC of **0.789 ± 0.025**,
becoming the final classification model. Feature selection remains disabled.

**Regression (RMSE, nested CV, lower is better):**

| Method | XGBoost | Gradient Boosting | HistGradientBoosting |
|---|---|---|---|
| None (all 50) | 2,097 | 2,085 | 2,115 |
| **rfe** | **2,014 (4/5, k 38)** | 2,035 (3/5) | 2,075 (3/5) |
| vote | 2,050 (3/5) | 2,028 (4/5) | 2,073 (4/5) |
| from_model | 2,075 (3/5) | 2,043 (4/5) | 2,102 (1/5) |
| kbest_f | 2,076 (3/5) | 2,092 (2/5) | 2,086 (2/5) |
| kbest_mutual_info | 2,079 (3/5) | 2,091 (2/5) | 2,099 (1/5) |

For regression, selection helps: with about 2,800 returning customers and a very noisy target, fewer columns fit
less noise. **XGBoost with `rfe`** passes the rule (better than XGBoost without selection on the mean and in 4 of
5 folds) and has the lowest RMSE of the setups that pass (gradient boosting + vote and HGB + vote also pass;
random forest + `rfe`, 2,011, does not: 3 of 5 folds, see section 5). RFE
keeps 38 of 50 columns and drops all 5 categorical columns, `prior_purchase_count`, `purchase_count_30d`,
`purchase_dayofweek`, `margin_rate`, `current_vs_prior_mean`, `global_discount` and one missingness flag.

In the final execution with tuning disabled, `feature_selection.k: 38` is used directly, corresponding to the value selected by Optuna on all development rows.

---

## 3. How we assess models

**Locked test set.** The latest 15% of the labelled rows (by date) are set aside and used once, at the end of
each run. They are never used to fit, tune or choose anything within each run. Rows less than 90 days before that period are
removed, because their 90-day answer window would overlap it.
Result: 5,312 development rows and 988 locked rows for classification; 2,799 and 506 for regression.
15% keeps about 1,000 rows (500 returners) to measure on, while leaving most of the history for development.

**Cross-validation on the development rows.** We use 5 folds in time order (`PurgedTimeSeriesSplit`): each fold
trains on the past and validates on the next period, with an expanding training window. Rows are only used for
training if their 90-day answer window ends before the validation period starts (the 90-day purge).
Why not random K-fold: the Kaggle rows are strictly later than the training rows, and one customer appears in
many rows. Random folds would let the model learn from a customer's future purchases.

**Baselines.** Every run reports a floor to beat:
- Classification: AUC 0.50, and F1 0.711 when everyone is predicted to return.
- Regression: RMSE 2,557 when every customer is predicted the training mean.

**Comparing two options.** Differences are read per fold, and with the corrected paired t-test, because the
folds vary much more than most differences between options (AUC 0.74–0.82 between folds).

**No leakage, checked.** `python check_leakage.py` confirms that the model inputs hold no target, identifier or
date; that cleaning uses only the row itself; the 90-day gaps before the locked test set and in every fold; and
that each Kaggle row gets the same prediction alone, in a shuffled order or with all rows together. Each check
was shown to fail when the matching leak was planted on purpose.

**Reproducibility.** Every random step has a fixed seed (`random_state: 42` in `config.yaml`: target encoder
folds, models, tuning, feature selection), so a run with the same data and settings gives the same results.
Confirmed: re-running an earlier configuration after the code clean-up gave the same fold scores to 10 decimal
places.

The final execution uses fixed hyperparameters selected previously with Optuna. The nested-CV estimates remain the reference for comparing the model-selection procedures; fixed-parameter CV results are reported separately because those settings were chosen using the same development data.

---

## 4. Classification: will the customer return within 90 days?

### Metrics and decision threshold

- **ROC AUC** is used to choose models and settings. It measures how well the model ranks returners above
  non-returners and does not depend on the threshold, so it is stable across folds.
- **F1** is reported because Kaggle scores it, together with average precision and accuracy.
- **Decision threshold: 0.47 in the final execution**, chosen automatically (`threshold: auto`). The F1-best thresholds across the five
  outer folds were 0.47, 0.42, 0.33, 0.54 and 0.48. Their median is 0.47.
  - F1 out-of-fold: 0.750 at 0.50, **0.753 at 0.47**.
  - Honest F1, with each fold's threshold selected on the other folds: **0.751**.
  - Locked test: 0.772 at 0.50, **0.779 at 0.47**.
  - The earlier nested-CV run, with tuning enabled, selected a threshold of 0.49 and obtained locked-test F1 0.773.
- The threshold is recomputed whenever the pipeline runs with `threshold: auto`. With tuning disabled, it is calculated from out-of-fold predictions using the fixed final CatBoost hyperparameters.

### Models compared

All 11 algorithms were originally run on the same setup: the 47 candidates plus the 3
missingness flags, the same 5 folds, tuning on (nested CV, 50 trials). Each model was run without selection and
with `kbest_f` (`k` tuned 5–40); the other four selection methods were tested on the three closest models
(section 2). The rule of section 2 is applied to each model: selection is switched on only if it beats the same
model without selection on the mean and in at least 4 of 5 folds. The models are then ranked by the mean of their
chosen setup. All original runs: `results/grid_20261221.csv`; reports: `results/run_classification_<run>.txt`.

The table below documents the original 50-trial comparison. CatBoost was subsequently evaluated with a wider
hyperparameter search space and 100 Optuna trials, as described below.

| Model | No Selection | + `kbest_f` (folds better) | Chosen Setup | ROC AUC (nested CV, mean ± std) | F1 (out-of-fold) | Threshold | Train–Val Gap | ROC AUC, Fixed Settings* | Locked Test ROC AUC / F1 | Run |
|---|---|---|---|---|---|---|---|---|---|---|
| **Oblique Random Forest** | **0.7878** | 0.7885 (3/5) | No selection | **0.788 ± 0.026** | 0.750 | 0.48 | +0.059 | 0.788 | 0.812 / 0.787 | 20261220_031647 |
| CatBoost | 0.7861 | 0.7859 (2/5) | No selection | 0.786 ± 0.028 | 0.748 | 0.45 | +0.052 | 0.787 | 0.815 / 0.784 | 20261220_015941 |
| Random Forest | 0.7856 | 0.7856 (2/5) | No selection | 0.786 ± 0.027 | 0.750 | 0.38 | +0.076 | 0.785 | 0.811 / 0.787 | 20261220_041740 |
| Logistic Regression | 0.7852 | 0.7852 (3/5) | No selection | 0.785 ± 0.030 | 0.748 | 0.43 | −0.015 | 0.786 | 0.808 / 0.785 | 20261221_004000 |
| XGBoost | 0.7852 | 0.7769 (2/5) | No selection | 0.785 ± 0.028 | 0.748 | 0.41 | +0.040 | 0.787 | 0.815 / 0.796 | 20261221_010140 |
| LightGBM | 0.7830 | 0.7752 (2/5) | No selection | 0.783 ± 0.026 | 0.748 | 0.45 | +0.026 | 0.782 | 0.809 / 0.783 | 20261221_010759 |
| Gradient Boosting | 0.7823 | 0.7765 (2/5) | No selection | 0.782 ± 0.028 | 0.742 | 0.42 | +0.027 | 0.781 | 0.808 / 0.769 | 20261221_004231 |
| AdaBoost | 0.7802 | 0.7760 (1/5) | No selection | 0.780 ± 0.029 | 0.739 | 0.44 | −0.000 | 0.782 | 0.816 / 0.778 | 20261221_004207 |
| HistGradientBoosting | 0.7797 | 0.7755 (3/5) | No selection | 0.780 ± 0.030 | 0.743 | 0.40 | +0.030 | 0.785 | 0.808 / 0.746 | 20261221_005524 |
| Naive Bayes | 0.7791 | 0.7765 (0/5) | No selection | 0.779 ± 0.026 | 0.741 | 0.05 | −0.044 | 0.780 | 0.792 / 0.786 | 20261221_004007 |
| Decision Tree | 0.7418 | **0.7526 (4/5)** | `kbest_f`, k 10 | 0.753 ± 0.033 | 0.730 | 0.35 | +0.032 | 0.748 | 0.785 / 0.753 | 20261221_004121 |
| *Floors* | | | | *0.500* | *0.711 (all predicted to return)* | | | | *0.500 / 0.746* | |

*The same model scored with the fixed settings used in the corresponding experiment (no tuning inside the folds).
Those settings were tuned earlier on the same folds, so this column may be optimistic; the nested score is the
preferred estimate.

- **Selection helps only the decision tree** in the original comparison (0.742 → 0.753, 4 of 5 folds), which
  overfits easily and gains from fewer columns. For every other model, all 50 transformed columns are as good
  or better, so selection stays off for classification.
- **The top five original models are within 0.003 ROC AUC**, far less than the variation between folds
  (std about 0.03). Logistic regression is almost as good as the tree ensembles, so much of the signal is simple.
- The nested scores are equal to or slightly below the fixed-settings column for most models: tuning inside
  each fold does not reuse the outer validation rows.
- Naive Bayes needs a threshold of 0.05: its probabilities are pushed towards 0 and 1, so they are not
  reliable as calibrated probabilities.
- The locked test was not used as the model-selection criterion (XGBoost had the highest locked F1,
  0.796, in the original comparison, but a lower CV score).

### Expanded CatBoost search

After the original comparison, CatBoost was evaluated with a wider hyperparameter search space and
**100 Optuna trials**.

| Configuration | Optuna Trials | Feature Selection | Nested-CV ROC AUC |
|---|---:|---|---:|
| CatBoost, original search | 50 | None | 0.7861 |
| Oblique Random Forest | 50 | None | 0.7878 |
| **CatBoost, expanded search** | **100** | **None** | **0.7892** |

The expanded search improved CatBoost's nested-CV ROC AUC by approximately 0.0031 compared with its original
configuration and by 0.0014 compared with the oblique random forest.

The expanded CatBoost configuration improved on the original CatBoost configuration in 4 of 5 folds,
according to the final configuration notes.

Although the gain is small relative to fold-to-fold variation, CatBoost now has the highest documented
mean nested-CV ROC AUC and was therefore selected as the final classification model.

The nested-CV run `20261221_151544` achieved:

- **Nested-CV ROC AUC:** 0.789 ± 0.025.
- **Nested-CV average precision:** 0.839 ± 0.022.
- **Nested-CV F1:** 0.748 ± 0.024.
- **Nested-CV accuracy:** 0.715 ± 0.023.
- **Out-of-fold F1 at threshold 0.49:** 0.753.
- **Locked-test ROC AUC:** 0.815.
- **Locked-test F1:** 0.773.

With the selected hyperparameters fixed and tuning disabled, run `20261222_115412` achieved ROC AUC 0.791 ± 0.027 in CV, locked-test ROC AUC 0.814 and locked-test F1 0.779 at threshold 0.47. These fixed-setting CV results are not used to replace the nested-CV estimate for model selection.

### Tuning

Optuna was used with 50 trials for the original model comparison and regression, and **100 trials for the final CatBoost
classification model**, scored on 3 inner time-ordered folds. It runs inside each outer fold (nested CV), so the
reported nested score is not measured on rows used to choose the fold's settings.

Search ranges were narrowed after an initial round with wide ranges: many models preferred small,
regularised settings, while larger trees tended to overfit. For example, random forest regression with
depth 30 had a train–validation gap of +952 RMSE. Ranges whose best value sat on an edge were widened instead.

For the final CatBoost experiment, the search space was expanded to allow more iterations, lower learning
rates and additional regularisation through `random_strength`.

The final CatBoost search ranges are:

- `iterations`: 50–1,500
- `learning_rate`: 0.003–0.3
- `depth`: 2–9
- `l2_leaf_reg`: 0.3–50
- `random_strength`: 0.1–20

The selected CatBoost configuration stored in `config.yaml` is:

- `iterations`: 1131
- `learning_rate`: 0.006494
- `depth`: 4
- `l2_leaf_reg`: 8.434
- `random_strength`: 12.16
- `random_seed`: 42

During the tuning experiments, the size of the regression feature-selection step (`k`) was tuned together with the model, with the selected configuration retaining 38 features.

**Tuning is disabled in the final `config.yaml` for both tasks.** The final execution uses the selected hyperparameters and `k = 38` directly, avoiding the need to repeat Optuna when the project is run. The nested-CV results remain the reference for model selection.

---

## 5. Regression: how much will a returning customer spend?

### Approach

- **Trained only on customers who returned** and have a recorded spend. The spend is defined only for them, and
  the brief grades it on customers who actually returned. 196 rows marked "returned" have no spend and are
  excluded.
- **Coherence with the classifier.** The spend is predicted for every row, but reported only for rows the
  classifier predicts will return. Negative predictions are set to 0. The full prediction file also gives
  `spend_if_returns` for every row and `expected_spend` = probability of returning × predicted spend.
- **Target in euros, not log.** Predicting log(spend) and converting back gives roughly the median, which
  under-predicts the large spenders: RMSE 2,178 vs 1,947 (tested with HGB on the earlier feature list).
- **RMSE chooses the model; MAE and R² are reported.** RMSE weighs large errors more, and the large spenders
  are the customers the commercial team most needs to get right. MAE gives the typical error in euros, and R²
  the share of the variation explained; together the three are what the brief asks for on the test set.

### Models compared

All 10 algorithms were originally run on the same setup as the selected model: the 47 candidates plus the 3
missingness flags, the same 5 folds, tuning on (nested CV, 50 trials). Each model was run without selection and
with `rfe` (`k` tuned 5–40); the other four selection methods were tested on the three closest models (section
2). The rule of section 2 is applied to each model, and the models are ranked by the RMSE of their chosen setup.
EUR, CV on the 2,799 development returners; lower RMSE and MAE are better. All runs:
`results/grid_20261221.csv`; reports: `results/run_regression_<run>.txt`.

| Model | No Selection | + `rfe` (folds better) | Chosen Setup | RMSE (nested CV, mean ± std) | MAE | R² | Train–Val Gap (RMSE) | RMSE, Fixed Settings* | Locked Test RMSE / MAE / R² | Run |
|---|---|---|---|---|---|---|---|---|---|---|
| **XGBoost** | 2,097 | **2,014 (4/5)** | `rfe`, k 38 | **2,014 ± 228** | 1,289 | **0.324** | +574 | 2,018 | 2,204 / 1,160 / 0.514 | 20261220_060056 |
| Gradient Boosting | 2,085 | 2,035 (3/5) | `vote`, 2,028 (4/5) | 2,028 ± 277 | 1,285 | 0.316 | +603 | 2,046 | 2,204 / 1,140 / 0.514 | 20261220_051340 |
| Random Forest | 2,048 | 2,011 (3/5) | No selection | 2,048 ± 246 | 1,297 | 0.306 | +769 | 2,066 | 2,252 / 1,164 / 0.493 | 20261221_011356 |
| HistGradientBoosting | 2,115 | 2,075 (3/5) | `vote`, 2,073 (4/5) | 2,073 ± 291 | 1,296 | 0.289 | +746 | 1,999 | 2,257 / 1,164 / 0.490 | 20261220_045523 |
| Oblique Random Forest | 2,253 | 2,078 (4/5) | `rfe`, k 29 | 2,078 ± 282 | 1,318 | 0.284 | +804 | 2,068 | 2,319 / 1,197 / 0.462 | 20261221_012008 |
| LightGBM | 2,090 | 2,075 (3/5) | No selection | 2,090 ± 310 | 1,326 | 0.271 | +753 | 2,112 | 2,189 / 1,155 / 0.521 | 20261221_012544 |
| Decision Tree | 2,092 | 2,113 (3/5) | No selection | 2,092 ± 291 | 1,309 | 0.276 | +488 | 2,116 | 2,432 / 1,243 / 0.408 | 20261221_011253 |
| CatBoost | 2,187 | 2,131 (2/5) | No selection | 2,187 ± 334 | 1,372 | 0.211 | +1,088 | 2,099 | 2,078 / 1,137 / 0.568 | 20261221_013031 |
| AdaBoost | 2,263 | 2,162 (3/5) | No selection | 2,263 ± 320 | 1,528 | 0.164 | +794 | 2,252 | 2,141 / 1,269 / 0.541 | 20261221_012206 |
| Ridge (linear baseline) | 2,477 | 2,206 (2/5) | No selection | 2,477 ± 791 | 1,726 | −0.176 | +945 | 2,497 | 2,531 / 1,327 / 0.359 | 20261221_011151 |
| *Floor (training mean)* | | | | *2,557* | | | | | | |

*The same model scored with the fixed settings used in the corresponding experiment (no tuning inside the
folds). Those settings were tuned earlier on the same folds, so this column may be optimistic; the nested score is
the preferred estimate.

For gradient boosting and HistGradientBoosting, `vote` (section 2) passes the rule and has the best mean of
their passing methods.

- **XGBoost + `rfe` is the best setup that passes the rule.** Random forest + `rfe` has a slightly lower mean
  (2,011 vs 2,014) but beats random forest without selection in only 3 of 5 folds, so under the rule it counts as
  a tie and random forest stays without selection (2,048). The lowest number alone does not decide.
- Selection lowers the RMSE of 8 of the 10 models, but only XGBoost and the oblique random forest (and, with
  `vote`, gradient boosting and HGB) pass the 4-of-5 bar. With about 2,800 noisy rows, fewer columns fit less
  noise.
- **Ridge is barely better than the floor** (2,477 vs 2,557; mean R² −0.18 because one fold has a very large
  error, std 791): the target is very skewed and its relations with the features are not linear.
- On the locked test CatBoost and AdaBoost have a lower RMSE than XGBoost. We still choose by CV: differences of
  about ±100 RMSE on 506 customers are within the noise, and choosing on the locked test would turn it into a
  tuning set.

**Final model:** XGBoost with RFE, both selected together (`n_estimators 265, learning_rate 0.063, max_depth 1,
min_child_weight 52.8, subsample 0.91, colsample_bytree 0.57, reg_lambda 1.10, reg_alpha 2.09`, 38 columns).
Depth-1 trees: each tree uses one column, so the model is a sum of one-column effects, which suits the small and
noisy regression set. The nested-CV locked test (506 returning customers) achieved RMSE 2,204, MAE 1,160
and R² 0.514, better than the earlier HGB (2,317 / 1,193 / 0.46).

The final fixed-parameter execution (`20261222_115412`) achieved CV RMSE **1,973 ± 252**, MAE **1,262** and R² **0.353**, with locked-test RMSE **2,198**, MAE **1,159** and R² **0.516**. These fixed-setting results are reported separately from the nested-CV results used to select the model.

---

## 6. Tested and not adopted

Every option below is still in the code and can be switched on in `config.yaml`, so each test can be repeated.

| Test | Task | Result | Decision |
|---|---|---|---|
| Encoders: one-hot, ordinal, count instead of target (tuned, nested CV, earlier feature set) | Classification | CatBoost ROC AUC −0.0015 / −0.0038 / −0.0024; other models within ±0.002 | Target |
| Same | Regression | No change (the earlier regression feature set had no categorical column) | Target |
| Scalers: none, standard, min-max instead of robust (earlier feature set) | Both | No difference for the tree models (CatBoost ±0.0005; regression ±6 RMSE): splits depend only on the order of values | Robust (kept for the linear models and the KNN imputer) |
| Imputers: mean, KNN, iterative, random forest instead of median (earlier feature set; the last two with 20 trials) | Both | KNN helped 4 of 6 models slightly (+0.001–0.002 AUC; −6 to −15 RMSE) but not CatBoost (3/5 folds) or HGB (2/5) | Median |
| No outlier capping (earlier feature set) | Both | CatBoost −0.0011 AUC; regression −3 to −5 RMSE in 1–3 of 5 folds | Winsorising |
| Log-transformed spend target (`log_target`) | Regression | HGB, earlier feature set: RMSE 2,178 vs 1,947: converting back from the log gives roughly the median and under-predicts large spenders | Off |
| Recency weights: recent purchases count more, weight halves every 4 / 2 / 1 years (`recency_weights`) | Regression | RMSE 1,941 / 1,943 / 1,967 vs 1,925 without (HGB, earlier feature set) | Off |
| Sliding training window: train only on the last 4 or 6 years, in the folds and in the final model (`cv.max_train_years`, earlier feature set) | Classification | ROC AUC 0.786 / 0.785 vs 0.786 (CatBoost); the other models within ±0.001; never better in ≥ 4/5 folds | All years |
| Same | Regression | HGB +41 / −11 RMSE (0/5 and 1/5 folds); XGBoost −3 / −3 | All years |
| Correcting the mean bias of the spend predictions | Regression | HGB, earlier feature set: gain below 1% | Not used |
| "Very long gap" fill (3,650 days) for customers without history | Classification | Earlier feature set: +0.0007 ROC AUC, 2 of 5 folds | Replaced by `recency_score` / `purchase_rate` |
| Feature selection methods | Both | See section 2: classification none passes the rule (best `kbest_f`, 3/5 folds); regression `rfe` passes (4/5) | Classification off; regression `rfe` |
| Expanded CatBoost hyperparameter search | Classification | Increasing the search to 100 trials and widening the ranges improved nested-CV ROC AUC from 0.7861 to 0.7892 | **Adopted** |

---

## 7. Best and final models

### The three best models per task (cross-validation)

| Task | Rank | Model | CV Score (nested) | Locked Test |
|---|---|---|---|---|
| Classification | 1 | **CatBoost, expanded search, no selection** | **ROC AUC 0.789 ± 0.025, F1 0.753** | **ROC AUC 0.815, F1 0.773** |
| | 2 | Oblique Random Forest, no selection | ROC AUC 0.788 ± 0.026, F1 0.751 | ROC AUC 0.812, F1 0.787 |
| | 3 | CatBoost, original search, no selection | ROC AUC 0.786 ± 0.028, F1 0.749 | ROC AUC 0.815, F1 0.784 |
| Regression | 1 | **XGBoost + RFE** | RMSE 2,014 ± 228, MAE 1,289, R² 0.324 | RMSE 2,204, MAE 1,160, R² 0.514 |
| | 2 | Gradient Boosting + Vote | RMSE 2,028 ± 277, MAE 1,285, R² 0.316 | RMSE 2,204, MAE 1,140, R² 0.514 |
| | 3 | Random Forest, no selection | RMSE 2,048 ± 246, MAE 1,297, R² 0.306 | RMSE 2,252, MAE 1,164, R² 0.493 |

The classification F1 values in this table are out-of-fold scores at each run's selected threshold;
the reported nested-CV AUC is the mean across outer folds.

Setups with a selection method that did not pass the rule are not ranked (oblique random forest + `kbest_f` had
ROC AUC 0.789, random forest + `rfe` had RMSE 2,011; see sections 2 and 5).

### Classification model selection

The original 50-trial comparison favoured the oblique random forest over CatBoost.

**Oblique random forest vs CatBoost - original configurations (47 candidates, no selection):**

| Fold | Oblique RF | CatBoost | Difference |
|---|---|---|---|
| 1 | 0.784 | 0.790 | −0.006 |
| 2 | 0.805 | 0.803 | +0.002 |
| 3 | 0.748 | 0.739 | +0.009 |
| 4 | 0.816 | 0.811 | +0.005 |
| 5 | 0.786 | 0.787 | −0.001 |
| **Mean** | **0.788** | **0.786** | **+0.002 (3/5)** |

The original oblique random forest had a slightly larger train–validation gap (+0.059 vs +0.052), a lower
recall on first purchases (0.22 vs 0.36, 332 rows), and required SHAP's model-agnostic explainer rather than the
standard tree explainer.

After expanding the CatBoost search space to 100 trials, CatBoost achieved a nested-CV ROC AUC of
**0.789 ± 0.025**, improving on both its original configuration (0.7861) and the oblique random forest (0.7878).

The model is chosen by the best mean nested-CV ROC AUC, so the final classifier is now **CatBoost**. The
difference is small relative to variation between folds. The locked test was not used as the model-selection criterion.

### Final models

| | Classification | Regression |
|---|---|---|
| Model | **CatBoost** | **XGBoost** |
| Feature selection (in the pipeline) | None: all 50 columns | `rfe` (linear model): 38 of 50 columns |
| Settings (`config.yaml`) | 1,131 iterations; `learning_rate 0.006494`, `depth 4`, `l2_leaf_reg 8.434`, `random_strength 12.16` | `n_estimators 265, learning_rate 0.063, max_depth 1, min_child_weight 52.8, subsample 0.91, colsample_bytree 0.57, reg_lambda 1.10, reg_alpha 2.09` |
| Where the settings come from | Tuning on all development rows using the expanded 100-trial search (run 20261221_151544) | Tuning on all development rows (run 20261221_151544) |
| Decision threshold | **0.47** in the final fixed-parameter execution | – |
| Preprocessing | Target encoder, robust scaler, median + KNN imputation, winsorising | Same |
| Training window | All years | All years |
| Honest CV estimate (nested) | ROC AUC 0.789 ± 0.025, F1 0.753 (honest 0.749) | RMSE 2,014, MAE 1,289, R² 0.324 |
| Train–validation gap (nested CV) | −0.005 AUC | +574 RMSE |
| Locked test (nested-CV run) | ROC AUC 0.815, F1 0.773 (threshold 0.49) | RMSE 2,204, MAE 1,160, R² 0.514 |
| Final fixed-parameter CV | ROC AUC 0.791 ± 0.027 | RMSE 1,973 ± 252, MAE 1,262, R² 0.353 |
| Final fixed-parameter locked test | ROC AUC 0.814, F1 0.779 | RMSE 2,198, MAE 1,159, R² 0.516 |
| Why | Best documented mean nested-CV ROC AUC after the expanded search; no selection method passes the rule | `rfe` passes the rule; lowest RMSE of the 10 models' chosen setups |

The selected configurations are fixed in the final `config.yaml`, with tuning disabled for both tasks. This avoids repeating Optuna during execution while preserving the hyperparameters chosen in the tuning experiments.

The nested-CV scores are used to compare and select the models. The fixed-parameter results are reported separately because the settings were previously selected using the same development data and therefore may give an optimistic estimate of generalization performance.

After evaluation, both models are refit on every labelled row, including the locked-test rows, for generating the final predictions.

**Kaggle:** the previously documented submission scored F1 0.795 on the public leaderboard.
This score should be associated with the corresponding submitted file rather than assumed to belong to the
latest CatBoost submission without verification.

---

## 8. Overfitting

Every run report measures overfitting in three ways:
- The **train–validation gap** per fold: the score on the rows the model trained on, compared with the next
  period.
- With tuning on, the **optimism** of the tuning: the score Optuna saw on its inner folds, compared with the
  outer folds.
- The **locked test**: the final check on the most recent rows, not used for model selection.

The nested-CV results below are retained as the main overfitting assessment of the selection procedures. The final execution uses fixed hyperparameters and is reported separately.

### Classification: a small gap

**Nested CV with tuning (`20261221_151544`):**

| Fold | Train AUC | Validation AUC | Gap |
|---|---:|---:|---:|
| 1 | 0.753 | 0.799 | −0.045 |
| 2 | 0.769 | 0.790 | −0.020 |
| 3 | 0.787 | 0.748 | +0.039 |
| 4 | 0.810 | 0.817 | −0.007 |
| 5 | 0.803 | 0.792 | +0.010 |
| **Mean** | | **0.789** | **−0.005** |

- The selected CatBoost model had a very small, slightly negative mean train–validation AUC gap during nested CV.
- The third fold was the most difficult period, with validation AUC 0.748 and a positive gap of 0.039.
- The nested-CV run's locked test achieved ROC AUC 0.815, above the nested-CV mean of 0.789.
- The model uses depth-4 trees, a low learning rate, L2 regularisation and random-strength regularisation.
- Optuna's mean inner-fold score was 0.764, below the honest outer-fold score of 0.789. Thus, there was no
  positive average inner-to-outer optimism for this run, although this does not prove that the broader
  model-selection process is free of optimism.

**Final fixed-parameter execution (`20261222_115412`):**

The fixed-parameter CatBoost achieved mean CV ROC AUC **0.791**, with a mean train–validation gap of **+0.024**. The locked test achieved ROC AUC **0.814**.

The difference between the two evaluations reflects the use of fold-specific tuned configurations in nested CV versus the same final hyperparameters in every fold when tuning is disabled.

### Regression: a moderate gap, explained by the noisy target

**Nested CV with tuning (`20261221_151544`):**

| Fold | Train RMSE | Validation RMSE | Gap |
|---|---:|---:|---:|
| 1 | 1,309 | 2,107 | 798 |
| 2 | 1,349 | 2,174 | 825 |
| 3 | 1,339 | 1,623 | 284 |
| 4 | 1,627 | 2,157 | 530 |
| 5 | 1,576 | 2,010 | 434 |
| **Mean** | | **2,014** | **+574** |

- The gap is largest in the first two folds, which train on the fewest rows. The final model is trained
  on every labelled row.
- Spend is very noisy: a few customers spend much more than the rest, so some gap cannot be avoided.
  The validation RMSE stays below the floor of 2,557 (predicting the mean).
- On the nested-CV run's locked test, RMSE was higher (2,204), but R² was also higher (0.514 vs 0.324 in CV). This is compatible
  with greater target variability during that period, although it does not rule out overfitting.
- Tuning was optimistic on its inner folds (1,774 vs 2,014 on the outer folds), so the nested score is
  the one reported and used for model comparison.

**Final fixed-parameter execution (`20261222_115412`):**

The final XGBoost + RFE configuration achieved mean CV RMSE **1,973**, a mean train–validation RMSE gap of **+512**, and locked-test RMSE **2,198**.

These results describe the chosen fixed configuration rather than the full tuning procedure and should not replace the nested-CV estimates when comparing models.

### What we did against it

- **Regularised trees:** the final CatBoost classifier uses depth-4 trees, L2 regularisation, random-strength
  regularisation and a low learning rate. XGBoost regression uses depth-1 trees, a minimum child weight of
  approximately 53 and L1 / L2 penalties. Untuned forests had an AUC gap of about +0.2, and random forest regression
  with depth 30 had an RMSE gap of +952 or more.
- **Narrower search ranges** towards small trees, after the first tuning round showed that large trees overfit.
  The final CatBoost search was widened where additional flexibility and regularisation improved results.
- **Nested CV for model selection:** for regression Optuna's inner score was about 190–290 RMSE more
  optimistic than the outer folds for every model, so nested scores are used for comparison.
- **Feature selection inside the pipeline:** regression keeps 38 of 50 columns (RFE), which lowered nested-CV RMSE
  from 2,097 to 2,014; selecting inside each fold keeps the estimate honest.
- **Shorter training windows were rejected** partly because they raised the gap (classification +0.013 → +0.029
  with 4 years, earlier feature set).

---

## 9. Deployment

- `python main.py` trains both models from the raw data, assesses them and saves them in `models/`
  (`classifier.joblib`, `regressor.joblib`, `threshold.json`). `--task classification|regression|both` trains
  only one task or both and reuses the other's saved model; `--train-years N` overrides the training window.
- `python predict.py batch …` writes the Kaggle file and the spend file without retraining.
- `python predict.py single …` is the client interface: for one new purchase, it returns the probability of
  returning, the decision and the expected spend.

The client interface was tested with a brand-new customer (no history, not in `clientes.csv`), with a customer
who has no history but is known in `clientes.csv`, and with a returning customer.

The default configuration runs with tuning disabled, using the previously selected CatBoost and XGBoost + RFE hyperparameters. Explainability and Open-Ended Analysis run as part of the full pipeline when enabled.

---

## 10. Explainability

We used three methods to understand the models' predictions:

- **Permutation importance:** measures how much performance drops when a feature is shuffled across the
  5 time-series CV folds.
- **SHAP:** identifies the most influential features overall and explains individual predictions.
- **LIME:** provides a second explanation for individual classification predictions.

The global results below come from the saved model explanation outputs in `results/shap/`, corresponding to the final fixed-parameter configuration.

### Classification - CatBoost (final model)

For the final CatBoost model, both permutation importance and SHAP identify variables related to purchase
history and frequency as important predictors.

**Top features by permutation importance:**

| Feature | Mean AUC Decrease |
|---|---:|
| `line_discount` | 0.00249 |
| `purchase_rate` | 0.00242 |
| `purchase_count_365d` | 0.00231 |
| `transport_method` | 0.00206 |
| `postal_area` | 0.00203 |

**Top features by mean absolute SHAP:**

| Feature | Mean Absolute SHAP |
|---|---:|
| `purchase_frequency` | 0.02589 |
| `purchase_rate` | 0.02497 |
| `spend_365d` | 0.02038 |
| `prior_mean_gap_days` | 0.01716 |
| `purchase_count_365d` | 0.01479 |

- `purchase_rate`, `purchase_count_365d` and `purchase_frequency` describe how frequently customers purchase
  and how much history is available.
- `line_discount`, `transport_method` and `postal_area` also appear among the strongest permutation-importance
  features, suggesting that transaction and contextual variables provide additional predictive information.
- The rankings differ because permutation importance measures the reduction in predictive performance when
  a variable is shuffled, whereas SHAP measures the magnitude of its contribution to predictions.
- The individual contributions of correlated history variables should be interpreted cautiously because
  their predictive information may overlap.

LIME is used to provide an additional local explanation for classification predictions. Individual SHAP and LIME plots are available in `results/shap/classification/local/`.

### Regression - XGBoost with RFE (final model)

The final XGBoost model uses RFE to retain 38 of the 50 transformed features.

**Top features by permutation importance (increase in RMSE when shuffled):**

| Feature | RMSE Increase (€) |
|---|---:|
| `spend_per_year` | 140.72 |
| `spend_365d` | 72.95 |
| `spend_90d` | 49.16 |
| `purchase_count_180d` | 37.10 |
| `purchase_month` | 22.48 |

**Top features by mean absolute SHAP:**

| Feature | Mean Absolute SHAP (€) |
|---|---:|
| `spend_per_year` | 486.24 |
| `spend_365d` | 417.83 |
| `purchase_month` | 149.32 |
| `purchase_count_90d` | 117.48 |
| `spend_per_detail` | 110.81 |

- `spend_per_year` is the most important feature in both methods, suggesting that historical spending
  intensity is particularly relevant to expected future spending.
- `spend_365d` is also highly important, confirming that recent annual spending provides predictive
  information beyond purchase frequency alone.
- `purchase_month` appears prominently in both rankings, indicating that seasonal information can
  influence predicted spending.
- `purchase_count_90d` and `spend_per_detail` contribute to spending predictions, although they are
  ranked differently by permutation importance.
- SHAP measures contributions in euros for the regression model, whereas permutation importance measures
  how much RMSE increases when a feature is shuffled.

Individual SHAP plots for regression are available in `results/shap/regression/local/`.

### Conclusion

**Purchase history and purchase frequency are especially important for predicting repeat purchases, while
historical spending intensity is particularly important for predicting future spending.**

These explanations help the commercial team understand which customer characteristics influence the models'
predictions and support more informed customer prioritisation.

Permutation importance and SHAP are complementary rather than interchangeable. Their rankings should be
interpreted alongside the model's predictive performance and the correlations between features.

Plots and rankings are saved in `results/shap/`.

---

## 11. Open-Ended - Customer Segmentation and Model Reliability

### 11.1 Customer Segmentation

**Objective.** Use model predictions to divide purchase occasions into groups and suggest commercial actions.

**Methodology.** Combined the predicted probability of returning with the predicted spending if the customer
returns. The classification threshold is read automatically from `models/threshold.json`, so it corresponds
to the final CatBoost classifier (**0.47** in the final execution). The median predicted spending is used as the
spending threshold to create four segments.

**Results.** Segmented 986 purchase occasions using the final model predictions:

| Segment | Purchases | Percentage | Commercial Action |
|---|---:|---:|---|
| High Value | 484 | 49.09% | Personalized retention |
| Growth Potential | 215 | 21.81% | Cross-selling and upselling |
| At Risk | 11 | 1.12% | Reactivation campaigns |
| Low Priority | 276 | 27.99% | Automated campaigns |

The corresponding segment-level predictions were:

| Segment | Average Return Probability | Average Spend if Returns (€) | Average Expected Spend (€) |
|---|---:|---:|---:|
| High Value | 0.78 | 3,464.95 | 2,862.48 |
| Growth Potential | 0.64 | 976.05 | 625.93 |
| At Risk | 0.43 | 1,832.67 | 788.33 |
| Low Priority | 0.35 | 730.88 | 257.60 |

**Conclusion.** Almost half of the purchase occasions (49.09%) belong to the High Value segment, combining
high predicted return probability with high spending potential.

Growth Potential represents 21.81% of purchase occasions. These are likely to return but have lower expected
spending if they do, so cross-selling or upselling strategies may be appropriate.

At Risk is the smallest segment (1.12%). These purchase occasions have relatively high predicted spending if
the customer returns but lower return probabilities, suggesting a potential opportunity for reactivation.

Low Priority represents 27.99% and combines lower return probability with lower predicted spending. More
automated, lower-cost engagement may be suitable.

This segmentation helps the company prioritize commercial actions based on predicted customer behavior.

The analysis considers purchase occasions, not unique customers, and the proposed actions have not been tested.

The spending threshold depends on the median prediction within the batch, so segment assignments may change
when the analysed population changes.

**Outputs:** `results/open_ended/`

### 11.2 Model Reliability by Customer Type

**Objective.** Compare model performance between first-time and returning customers using out-of-fold predictions.

**Methodology.** We compared classification performance using ROC AUC and regression performance using RMSE
and MAE, grouping observations by `is_first_purchase`.

The analysis reads the reports generated by the same `main.py` run, ensuring that the group-level metrics
correspond to the final fixed-parameter models.

**Results - Final CatBoost and XGBoost models:**

| Customer Type | Classification ROC AUC (n) | Recall | FPR | Regression RMSE | Regression MAE | Mean Spend |
|---|---|---|---|---|---|---|
| Returning Customer | 0.790 (4,097) | 0.81 | 0.42 | €1,997.9 | €1,275.2 | €2,048.9 |
| First Purchase | 0.603 (332) | 0.26 | 0.16 | €1,558.8 | €892.6 | €1,105.4 |

**Classification.** The final CatBoost model performs substantially better for returning customers than for
first-time customers (ROC AUC 0.790 vs. 0.603).

The difference is particularly visible in recall: the model identifies 81% of positive returning-customer
observations but only 26% of positive first-purchase observations using the selected threshold.

This suggests that the classification model relies heavily on historical purchasing information, which is
limited or unavailable for first-time customers.

The first-purchase group also has a lower false positive rate (0.16 versus 0.42), indicating that the model makes
relatively fewer positive predictions in that group. However, this comes at the cost of missing many actual returners.

**Regression.** First-time customers have lower RMSE (€1,558.8 vs. €1,997.9) and lower MAE
(€892.6 vs. €1,275.2), but their average spending is also substantially lower.

Relative to mean spending, MAE is approximately:

- Returning customers: 62.2%.
- First purchases: 80.8%.

Therefore, lower absolute errors do not necessarily indicate better relative predictive performance.

**Conclusion.** Customer history is particularly important for classification, while regression performance
must be interpreted in the context of each group's spending levels.

The results suggest that first-time customers remain a challenging group for the final classifier and may
benefit from additional features or a dedicated modelling strategy in future work.

**Limitation.** The first-purchase group is much smaller, especially for regression (77 observations vs.
2,256 for returning customers), making its performance estimates less stable.

**Outputs:** `results/open_ended/`

---

## Known limitations

- The ranges, features and models were compared on the same CV folds across many tuned runs. The best of many
  options may be slightly optimistic; the locked test provides a separate chronological evaluation within each run.
- The original classification model comparison used 50 Optuna trials. The final CatBoost classifier was selected
  after an additional expanded hyperparameter search with 100 trials. Repeated comparisons on the same
  development folds may introduce some model-selection optimism.
- The final execution uses fixed hyperparameters selected from the development data. Its fixed-setting CV results may be optimistic and should not replace the nested-CV scores used for model selection.
- Every model was compared on the 47 candidates with and without one selection method (`kbest_f` for
  classification, `rfe` for regression); all five methods were tested only on the three closest models per task.
- The encoder, scaler, imputer, outlier and training-window comparisons used an earlier feature set;
  they were not repeated with the 47 candidates and the selection step.
- The final CatBoost classifier is substantially weaker for first purchases (out-of-fold AUC 0.603 on 332 rows,
  recall 0.26) than for returning customers (AUC 0.790, recall 0.81). Most predictors describe purchase history,
  which first-time customers do not have.
- In the earliest outer fold, tuning's first inner fold trains on only 45 rows (3 days of July 2015), so the
  tuning inside that fold is noisier. The final settings come from tuning on all development
  rows, where every inner fold has at least 1,126 rows.
- LightGBM's `subsample` was in its search space but has no effect without `subsample_freq`, so its row sampling
  was not really tuned.
- The slow imputers (iterative, random forest) were compared with 20 tuning trials instead of 50.
- Results vary noticeably between folds (AUC std about 0.03, RMSE std about 240), so differences below that
  are not necessarily meaningful.
- Customer segmentation currently uses a batch-dependent median spending threshold, which should not be
  interpreted as a fixed operational threshold.
- Global SHAP and permutation-importance rankings are available for the final models. The individual SHAP
  and LIME explanations are retained as plots rather than described numerically in this document.
