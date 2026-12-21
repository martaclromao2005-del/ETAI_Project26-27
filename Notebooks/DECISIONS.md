# Decisions

What we decided at each step, the alternatives we tested and the evidence. Numbers come from the run reports in
`results/`, the scoreboard `results/runs.csv`, the comparison of every option on 20 Dec 2026
(`results/grid_20261220.csv`: 135 tuned runs, one row per option) and the notebooks in `Notebooks/` (`EDA.ipynb`,
`Feature_Engineering.ipynb`, `feature_selection.ipynb`, `feature_selection_auto.ipynb`). Every setting named here lives in `config.yaml`.

> DRAFT. Items marked **TODO** still need a decision or a check.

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
| Customer table `clientes.csv` (optional) | Joined on `customer_id`, left join, so no purchase is lost or duplicated (a duplicated customer stops the run). `commercial_region` was used by the earlier hand-picked classification list; the current 47 candidates use the purchase's own `postal_area` instead. `customer_since_year` is not used: tenure is already in the purchase row (`customer_tenure_days`). `street` is dropped (same information as the address) | 1,143 customers, one row each. `customer_since_year` is never later than the purchase year (0 of 6,534 rows), and the region does not change over time, so the table adds no future information |

Rows are never removed from the Kaggle file: every row needs a prediction.

---

## 2. Preprocessing and feature engineering

### Fixed-formula features (before the pipeline)
They use only the row itself, so they cannot leak information between rows (`add_engineered_features`).

| Feature | Formula | Why |
|---|---|---|
| `recency_score` | 90 / (90 + days since last purchase); 0 for a first purchase | Replaces the raw recency, which has no value for a first purchase. 90 days = 0.5 |
| `purchase_rate` | 90 / (90 + mean gap between purchases); 0 with fewer than 2 purchases | Replaces `prior_mean_gap_days`, where a fill of 0 would mean "buys every day" |
| `overdue_ratio` | days since last purchase ÷ usual gap | A customer late compared with their own rhythm returns less often |
| `spend_per_year` | past spend ÷ years as a customer | Spend level independent of tenure (regression) |
| `discount_rate`, `spend_per_detail` | discount ÷ total, total ÷ number of lines | Basket shape |
| `purchase_month` | month of the purchase | Seasonality (EDA) |
| `<col>_was_missing` | 1 when `days_since_previous_purchase`, `spend_365d` or `payment_type` was missing | Missingness is informative (EDA) |

Switching the raw recency and gap columns to `recency_score` / `purchase_rate` raised ROC AUC from 0.7839 to
0.7864 (regression unchanged), measured with the earlier hand-picked feature list. It replaced an earlier option that filled them with a "very long gap" of 3,650
days (+0.0007, 2 of 5 folds).

### Steps inside the pipeline
Everything that learns from data is part of the scikit-learn pipeline (`build_preprocessor`), so it is fitted
again on the training part of every fold and never sees validation rows.

| Step | Choice | Why | Tested? |
|---|---|---|---|
| Extreme values | Winsorising at the 1st and 99th percentile of the training rows | Keeps every customer (high spenders are real) but limits the pull of a few extreme values | Compared with no capping (20 Dec, earlier hand-picked list): no clear difference |
| Skewed money columns | `log1p` before scaling (`log_features`) | Shipping, discounts and purchase values are strongly right-skewed | Chosen from the EDA |
| Scaling | `RobustScaler` (median and IQR) | Not pulled by outliers; matters for the linear models and the KNN imputer, not for trees | Compared with none / standard / min-max (20 Dec, earlier hand-picked list): no difference for the tree models |
| Numeric gaps | Median | Simple and robust | Compared with mean, KNN, iterative and random-forest imputation (20 Dec, earlier hand-picked list): none better in ≥ 4/5 folds for CatBoost or HGB |
| Spend columns' gaps | KNN imputation, 5 neighbours (`knn_features`) | A missing spend is filled from customers with similar purchase history | Chosen from the EDA |
| Column with no value in a fold | Filled with 0 (`keep_empty_features`) | In the earliest tuning fold `overdue_ratio` is empty; every fold keeps the same columns | Scores unchanged |
| Categorical gaps | Own category "missing" | Missingness is informative | — |
| Categories | Target encoding with 5 internal folds | High cardinality (`transport_method` about 80 levels); one-hot would add dozens of sparse columns. Internal folds stop a row from seeing its own label | Compared with one-hot, ordinal and count encoding (20 Dec, earlier hand-picked list): target was best for CatBoost |

The 20 Dec comparisons of these steps were run on the earlier hand-picked feature lists, with CatBoost / HGB and the
two closest models of each task; they were not repeated with the 47 candidates and the selection step.

Order of the steps for each group of columns (`build_preprocessor`):

| Columns | Steps |
|---|---|
| Numeric | winsorise → scale → impute (median) |
| Skewed money / count columns (`log_features`) | winsorise → log1p → scale → impute (median) |
| Spend columns (`knn_features`) | log1p → winsorise → scale → KNN impute: the neighbours are found on comparable, scaled values |
| Categorical | impute ("missing" is a category) → target encode |
| Missingness flags | created before imputation, so they still show where the gaps were |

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
- **Effect on the final models:** small. Tree models (oblique random forest, XGBoost) split on the order of the values, and capping
  only merges the top 1% into one value. It matters more for the linear models and for the distances of the KNN
  imputer, where one extreme value would dominate.

### Feature selection
No feature list is picked by hand. Both tasks start from the same **47 candidate features** (every raw and
engineered column known at purchase time, `preprocessing` in `config.yaml`) plus the 3 missingness flags. A
selection step **inside the pipeline** can then choose the columns; it is switched on only where it passes the rule
below (regression, not classification). Because it is a pipeline step, it is fitted again on the training rows of
every fold and never sees the validation rows; its size (`k`) is tuned together with the model.

The five methods of the course are implemented (`feature_selection.method`, `build_selector` in `src/model.py`):

| Method | Type | What it keeps |
|---|---|---|
| `kbest_f` | filter | the `k` columns with the highest F statistic, each column on its own |
| `kbest_mutual_info` | filter | the `k` columns with the highest mutual information |
| `rfe` | wrapper | recursive feature elimination with a linear model, down to `k` columns |
| `from_model` | embedded | random-forest importance above the mean or median |
| `vote` | combined | columns chosen by at least `min_votes` of a random forest, gradient boosting and an L1 model |

`Notebooks/feature_selection.ipynb` and `Notebooks/feature_selection_auto.ipynb` compare them with `k = 10`. The choice was made on 20 Dec 2026 with every
method tuned (nested CV, `k` from 5 to 40), on the final model and the two closest models of each task
(`results/grid_20261220.csv`). "Folds better" compares with the same model and all 47 candidates, no selection.

**Classification** (ROC AUC, nested CV):

| Method | CatBoost | Columns kept | Oblique RF | Random forest |
|---|---|---|---|---|
| none (all 47) | 0.7861 | 50 | **0.7878** | 0.7856 |
| kbest_f | 0.7859 (2/5) | 32 | 0.7885 (3/5) | 0.7856 (2/5) |
| kbest_mutual_info | 0.7854 (2/5) | 38 | 0.7829 (1/5) | 0.7849 (1/5) |
| from_model | 0.7851 (3/5) | 14 | 0.7863 (3/5) | 0.7846 (3/5) |
| rfe | 0.7810 (3/5) | 40 | 0.7839 (1/5) | 0.7783 (1/5) |
| vote | 0.7801 (3/5) | – | 0.7846 (2/5) | 0.7848 (2/5) |

The rule for switching a method on: it must beat "no selection" with the same model on the mean **and** in at
least 4 of the 5 folds (counting folds alone would ignore how large each difference is). The model is then chosen by
the best mean. `Notebooks/feature_selection_auto.ipynb` applies this rule to the table above and checks that
`config.yaml` agrees.

For classification no method passes it, for any of the three models, so **selection is off**. The closest is
`kbest_f` with the oblique random forest (0.7885 vs 0.7878), better in only 3 of 5 folds: a tie, not a gain. With
the fixed `k = 10` of the notebooks no method passes either.

**Regression** (RMSE, nested CV, lower is better):

| Method | XGBoost | Gradient boosting | HistGradientBoosting |
|---|---|---|---|
| none (all 47) | 2,097 | 2,085 | 2,115 |
| **rfe** | **2,014** (4/5, k 38) | 2,035 (3/5) | 2,075 (3/5) |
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

**Earlier approach, replaced.** Until 19 Dec the feature lists were chosen by hand (groups added one at a time, then columns removed when they were no better than a
random-noise column in permutation importance). Those lists scored about the same for classification (AUC 0.7858
with 33 columns) and better for regression (RMSE 1,947 with 14 columns and HGB). We replaced them because the
selection is now automatic, uses the methods of the course and is re-fitted inside every fold; the cost is about
3% RMSE in regression (2,014 vs 1,947).

---

## 3. How we assess models

**Locked test set.** The latest 15% of the labelled rows (by date) are set aside and used once, at the end of
each run. They are never used to fit, tune or choose anything. Rows less than 90 days before that period are
removed, because their 90-day answer window would overlap it.
Result: 5,312 development rows and 988 locked rows for classification; 2,799 and 506 for regression.
15% keeps about 1,000 rows (500 returners) to measure on, while leaving most of the history for development.

**Cross-validation on the development rows.** We use 5 folds in time order (`PurgedTimeSeriesSplit`): each fold
trains on the past and validates on the next period, with an expanding training window. Rows are only used for
training if their 90-day answer window ends before the validation period starts (the 90-day purge).
Why not random K-fold: the Kaggle rows are strictly later than the training rows, and one customer appears in
many rows. Random folds would let the model learn from a customer's future purchases.

**Baselines.** Every run reports a floor to beat:
- classification: AUC 0.50, and F1 0.711 when everyone is predicted to return;
- regression: RMSE 2,557 when every customer is predicted the training mean.

**Comparing two options.** Differences are read per fold, and with the corrected paired t-test, because the
folds vary much more than most differences between options (AUC 0.74–0.82 between folds).

**No leakage, checked.** `python check_leakage.py` confirms that the model inputs hold no target, identifier or
date; that cleaning uses only the row itself; the 90-day gaps before the locked test set and in every fold; and
that each Kaggle row gets the same prediction alone, in a shuffled order or with all rows together. Each check
was shown to fail when the matching leak was planted on purpose.

**Reproducibility.** Every random step has a fixed seed (`random_state: 42` in `config.yaml`: target encoder
folds, models, tuning, feature selection), so a run with the same data and settings gives the same results.
Confirmed on 20 Dec 2026: re-running the 16 Dec configuration (hand-picked lists) gave the same fold scores to 10 decimal places
(ROC AUC 0.7858140759, RMSE 1,947.1109902863), after the code clean-up of 19 Dec.

---

## 4. Classification: will the customer return within 90 days?

### Metrics and decision threshold
- **ROC AUC** is used to choose models and settings. It measures how well the model ranks returners above
  non-returners and does not depend on the threshold, so it is stable across folds.
- **F1** is reported because Kaggle scores it, together with average precision and accuracy.
- **Decision threshold: 0.48**, chosen in every run (`threshold: auto`). In the nested-CV run of the final model,
  the F1-best threshold of each fold was 0.48, 0.51, 0.41, 0.48 and 0.47; we use their median. The F1 curve is flat
  near its peak, so the median of the folds moves less between runs than one pooled maximum. About 55–60% of
  customers return, so F1 rewards a cut that predicts slightly more returners than there are.
  - F1 out-of-fold: 0.749 at 0.5, **0.751 at 0.48**.
  - Honest F1, with each fold's threshold chosen on the other four folds: **0.750**, so choosing the threshold on
    the same folds barely inflates F1.
  - Locked test: 0.783 at 0.5, **0.787 at 0.48**.
- Tuning is on in the final run, so the threshold is chosen again with the settings, on the nested-CV
  out-of-fold predictions.

### Models compared

All 11 algorithms were run on 20–21 Dec 2026 on the same setup as the final model: the 47 candidates plus the 3
missingness flags, the same 5 folds, tuning on (nested CV, 50 trials). Each model was run without selection and
with `kbest_f` (`k` tuned 5–40); the other four selection methods were tested on the three closest models
(section 2). The rule of section 2 is applied to each model: selection is switched on only if it beats the same
model without selection on the mean and in at least 4 of 5 folds. The models are then ranked by the mean of their
chosen setup. All runs: `results/grid_20261221.csv`; reports: `results/run_classification_<run>.txt`.

| Model | No selection | + `kbest_f` (folds better) | Chosen setup | ROC AUC (nested CV, mean ± std) | F1 (out-of-fold) | Threshold | Train–val gap | ROC AUC, `config.yaml` settings\* | Locked test ROC AUC / F1 | Run |
|---|---|---|---|---|---|---|---|---|---|---|
| **Oblique random forest** | **0.7878** | 0.7885 (3/5) | no selection | **0.788 ± 0.026** | 0.750 | 0.48 | +0.059 | 0.788 | 0.812 / 0.787 | 20261220_031647 |
| CatBoost | 0.7861 | 0.7859 (2/5) | no selection | 0.786 ± 0.028 | 0.748 | 0.45 | +0.052 | 0.787 | 0.815 / 0.784 | 20261220_015941 |
| Random forest | 0.7856 | 0.7856 (2/5) | no selection | 0.786 ± 0.027 | 0.750 | 0.38 | +0.076 | 0.785 | 0.811 / 0.787 | 20261220_041740 |
| Logistic regression | 0.7852 | 0.7852 (3/5) | no selection | 0.785 ± 0.030 | 0.748 | 0.43 | −0.015 | 0.786 | 0.808 / 0.785 | 20261221_004000 |
| XGBoost | 0.7852 | 0.7769 (2/5) | no selection | 0.785 ± 0.028 | 0.748 | 0.41 | +0.040 | 0.787 | 0.815 / 0.796 | 20261221_010140 |
| LightGBM | 0.7830 | 0.7752 (2/5) | no selection | 0.783 ± 0.026 | 0.748 | 0.45 | +0.026 | 0.782 | 0.809 / 0.783 | 20261221_010759 |
| Gradient boosting | 0.7823 | 0.7765 (2/5) | no selection | 0.782 ± 0.028 | 0.742 | 0.42 | +0.027 | 0.781 | 0.808 / 0.769 | 20261221_004231 |
| AdaBoost | 0.7802 | 0.7760 (1/5) | no selection | 0.780 ± 0.029 | 0.739 | 0.44 | −0.000 | 0.782 | 0.816 / 0.778 | 20261221_004207 |
| HistGradientBoosting | 0.7797 | 0.7755 (3/5) | no selection | 0.780 ± 0.030 | 0.743 | 0.40 | +0.030 | 0.785 | 0.808 / 0.746 | 20261221_005524 |
| Naive Bayes | 0.7791 | 0.7765 (0/5) | no selection | 0.779 ± 0.026 | 0.741 | 0.05 | −0.044 | 0.780 | 0.792 / 0.786 | 20261221_004007 |
| Decision tree | 0.7418 | **0.7526 (4/5)** | `kbest_f`, k 10 | 0.753 ± 0.033 | 0.730 | 0.35 | +0.032 | 0.748 | 0.785 / 0.753 | 20261221_004121 |
| *Floors* | | | | *0.500* | *0.711 (all predicted to return)* | | | | *0.500 / 0.746* | |

\* The same model scored with the fixed settings in `config.yaml` (no tuning inside the folds). Those settings
were tuned earlier on the same folds, so this column is optimistic; the nested score is the honest one.

- **Selection helps only the decision tree** (0.742 → 0.753, 4 of 5 folds), which overfits easily and gains from
  fewer columns. For every other model all 50 columns are as good or better, which confirms that selection stays
  off for classification.
- **The top five are within 0.003 ROC AUC**, far less than the variation between folds (std about 0.03).
  Logistic regression is almost as good as the tree ensembles, so most of the signal is simple.
- The nested scores are equal to or slightly below the `config.yaml` column for most models: tuning inside each
  fold does not reuse the validation rows, so it cannot be optimistic.
- Naive Bayes needs a threshold of 0.05: its probabilities are pushed towards 0 and 1, so they are not usable as
  probabilities.
- The locked test was used only to confirm the choice, never to make it (XGBoost has the highest locked F1, 0.796,
  but a lower CV score).
- An earlier comparison of all 11 models on the hand-picked list (33 columns, 11–12 Dec) gave the same top group:
  random forest, CatBoost and oblique random forest within 0.001 ROC AUC.

### Random forest vs CatBoost (earlier hand-picked list)

With the earlier hand-picked list (33 columns), the two best models were tied on ROC AUC:

| Fold | Random forest | CatBoost | CatBoost − RF |
|---|---|---|---|
| 1 | 0.778 | 0.783 | +0.005 |
| 2 | 0.792 | 0.791 | −0.001 |
| 3 | 0.746 | 0.740 | −0.006 |
| 4 | 0.819 | 0.818 | −0.001 |
| 5 | 0.795 | 0.797 | +0.002 |
| **Mean** | **0.786** | **0.786** | **−0.0002** |

CatBoost wins 2 of 5 folds. The differences (±0.006) are far smaller than the variation between folds
(0.74–0.82), so neither model is better on ROC AUC. We chose CatBoost on the tie-breakers:

| | Random forest | CatBoost |
|---|---|---|
| F1 (Kaggle metric) | 0.752 | 0.753 |
| Train–validation gap | +0.049 | **+0.013** |
| Model size | 200 trees, depth up to 15 | **122 trees, depth 4** |
| Std over folds | **0.026** | 0.029 |

Both generalised equally well, but CatBoost did it with a much smaller model whose training score was almost the
same as its validation score, so it was the safer choice for the later Kaggle period. The locked test agreed
(ROC AUC 0.816 vs 0.810, F1 0.795 vs 0.777). With the 47 candidates the comparison changes:
see section 7.

### Tuning
Optuna, 50 trials, scored on 3 inner time-ordered folds. It runs inside each outer fold (nested CV), so the
reported score is never measured on rows that chose the settings.
Search ranges were narrowed after a first round with wide ranges (28–29 Nov): every model preferred small,
regularised settings, and the ones that chose large trees overfit. For example, random forest regression with
depth 30 had a train–validation gap of +952 RMSE. A leaf needs at least about 20 rows, so it is never built on one
customer's purchases. Ranges whose best value sat on an edge were widened instead.
Tuning stays on in the final run for both tasks; for regression the size of the selection step (`k`, 38 columns)
is tuned together with the model. The settings it chose are also written into
`config.yaml` (`model.<task>.params`); every random step is seeded, so the final run repeats the same search and
gives the same settings.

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

All 10 algorithms were run on 20–21 Dec 2026 on the same setup as the final model: the 47 candidates plus the 3
missingness flags, the same 5 folds, tuning on (nested CV, 50 trials). Each model was run without selection and
with `rfe` (`k` tuned 5–40); the other four selection methods were tested on the three closest models (section
2). The rule of section 2 is applied to each model, and the models are ranked by the RMSE of their chosen setup.
EUR, CV on the 2,799 development returners; lower RMSE and MAE are better. All runs:
`results/grid_20261221.csv`; reports: `results/run_regression_<run>.txt`.

| Model | No selection | + `rfe` (folds better) | Chosen setup | RMSE (nested CV, mean ± std) | MAE | R² | Train–val gap (RMSE) | RMSE, `config.yaml` settings\* | Locked test RMSE / MAE / R² | Run |
|---|---|---|---|---|---|---|---|---|---|---|
| **XGBoost** | 2,097 | **2,014 (4/5)** | `rfe`, k 38 | **2,014 ± 228** | 1,289 | **0.324** | +574 | 2,018 | 2,204 / 1,160 / 0.514 | 20261220_060056 |
| Gradient boosting | 2,085 | 2,035 (3/5) | `vote`, 2,028 (4/5)\*\* | 2,028 ± 277 | 1,285 | 0.316 | +603 | 2,046 | 2,204 / 1,140 / 0.514 | 20261220_051340 |
| Random forest | 2,048 | 2,011 (3/5) | no selection | 2,048 ± 246 | 1,297 | 0.306 | +769 | 2,066 | 2,252 / 1,164 / 0.493 | 20261221_011356 |
| HistGradientBoosting | 2,115 | 2,075 (3/5) | `vote`, 2,073 (4/5)\*\* | 2,073 ± 291 | 1,296 | 0.289 | +746 | 1,999 | 2,257 / 1,164 / 0.490 | 20261220_045523 |
| Oblique random forest | 2,253 | 2,078 (4/5) | `rfe`, k 29 | 2,078 ± 282 | 1,318 | 0.284 | +804 | 2,068 | 2,319 / 1,197 / 0.462 | 20261221_012008 |
| LightGBM | 2,090 | 2,075 (3/5) | no selection | 2,090 ± 310 | 1,326 | 0.271 | +753 | 2,112 | 2,189 / 1,155 / 0.521 | 20261221_012544 |
| Decision tree | 2,092 | 2,113 (3/5) | no selection | 2,092 ± 291 | 1,309 | 0.276 | +488 | 2,116 | 2,432 / 1,243 / 0.408 | 20261221_011253 |
| CatBoost | 2,187 | 2,131 (2/5) | no selection | 2,187 ± 334 | 1,372 | 0.211 | +1,088 | 2,099 | 2,078 / 1,137 / 0.568 | 20261221_013031 |
| AdaBoost | 2,263 | 2,162 (3/5) | no selection | 2,263 ± 320 | 1,528 | 0.164 | +794 | 2,252 | 2,141 / 1,269 / 0.541 | 20261221_012206 |
| Ridge (linear baseline) | 2,477 | 2,206 (2/5) | no selection | 2,477 ± 791 | 1,726 | −0.176 | +945 | 2,497 | 2,531 / 1,327 / 0.359 | 20261221_011151 |
| *Floor (training mean)* | | | | *2,557* | | | | | | |

\* The same model scored with the fixed settings in `config.yaml` (no tuning inside the folds). Those settings
were tuned earlier on the same folds, so this column is optimistic; the nested score is the honest one.

\*\* For gradient boosting and HistGradientBoosting, `vote` (tested on 20 Dec, section 2) passes the rule and has
the best mean of their passing methods.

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
- An earlier comparison on the hand-picked list (14 columns, 11–12 Dec) had HistGradientBoosting best (RMSE
  1,947); section 2 explains why that list was replaced.

**Final model:** XGBoost with RFE, both tuned together (`n_estimators 265, learning_rate 0.063, max_depth 1,
min_child_weight 52.8, subsample 0.91, colsample_bytree 0.57, reg_lambda 1.10, reg_alpha 2.09`, 38 columns).
Depth-1 trees: each tree uses one column, so the model is a sum of one-column effects, which suits the small and
noisy regression set. The locked test (506 returning customers) agrees with the choice: RMSE 2,204, MAE 1,160,
R² 0.51, better than the earlier HGB (2,317 / 1,193 / 0.46); it was not used to choose.

---

## 6. Tested and not adopted

Every option below is still in the code and can be switched on in `config.yaml`, so each test can be repeated.

| Test | Task | Result | Decision |
|---|---|---|---|
| Encoders: one-hot, ordinal, count instead of target (20 Dec, tuned, nested CV, earlier hand-picked list) | Classification | CatBoost ROC AUC −0.0015 / −0.0038 / −0.0024; other models within ±0.002 | Target |
| Same | Regression | No change (the hand-picked list had no categorical column) | Target |
| Scalers: none, standard, min-max instead of robust (20 Dec, earlier hand-picked list) | Both | No difference for the tree models (CatBoost ±0.0005; regression ±6 RMSE): splits depend only on the order of values | Robust (kept for the linear models and the KNN imputer) |
| Imputers: mean, KNN, iterative, random forest instead of median (20 Dec, earlier hand-picked list; the last two with 20 trials) | Both | KNN helped 4 of 6 models slightly (+0.001–0.002 AUC; −6 to −15 RMSE) but not CatBoost (3/5 folds) or HGB (2/5) | Median |
| No outlier capping (20 Dec, earlier hand-picked list) | Both | CatBoost −0.0011 AUC; regression −3 to −5 RMSE in 1–3 of 5 folds | Winsorising |
| Log-transformed spend target (`log_target`) | Regression | HGB, earlier hand-picked list: RMSE 2,178 vs 1,947: converting back from the log gives roughly the median and under-predicts large spenders | Off |
| Recency weights: recent purchases count more, weight halves every 4 / 2 / 1 years (`recency_weights`) | Regression | RMSE 1,941 / 1,943 / 1,967 vs 1,925 without (HGB, earlier hand-picked list, 3 Dec) | Off |
| Sliding training window: train only on the last 4 or 6 years, in the folds and in the final model (`cv.max_train_years`, 15 and 20 Dec, earlier hand-picked list) | Classification | ROC AUC 0.786 / 0.785 vs 0.786 (CatBoost); the other models within ±0.001; never better in ≥ 4/5 folds | All years |
| Same | Regression | HGB +41 / −11 RMSE (0/5 and 1/5 folds); XGBoost −3 / −3 | All years |
| Correcting the mean bias of the spend predictions | Regression | HGB, earlier hand-picked list: gain below 1% | Not used |
| "Very long gap" fill (3,650 days) for customers without history | Classification | Earlier hand-picked list: +0.0007 ROC AUC, 2 of 5 folds | Replaced by `recency_score` / `purchase_rate` |
| Feature lists chosen by hand (until 19 Dec) | Both | Classification AUC 0.7858 (33 columns), regression RMSE 1,947 (14 columns) | Replaced by the 47 candidates and a selection step in the pipeline where it passes the rule (section 2) |
| Feature selection methods | Both | See section 2: classification none passes the rule (best `kbest_f`, 3/5 folds); regression `rfe` passes (4/5) | Classification off; regression `rfe` |

---

## 7. Best and final models

### The three best models per task (cross-validation)

| Task | Rank | Model | CV score (nested) | Locked test |
|---|---|---|---|---|
| Classification | 1 | **Oblique random forest, no selection** | ROC AUC 0.788 ± 0.026, F1 0.751 | ROC AUC 0.812, F1 0.787 |
| | 2 | CatBoost, no selection | ROC AUC 0.786 ± 0.028, F1 0.749 | ROC AUC 0.815, F1 0.784 |
| | 3 | Random forest, no selection | ROC AUC 0.786 ± 0.027, F1 0.751 | ROC AUC 0.811, F1 0.787 |
| Regression | 1 | **XGBoost + rfe** | RMSE 2,014 ± 228, MAE 1,289, R² 0.324 | RMSE 2,204, MAE 1,160, R² 0.514 |
| | 2 | Gradient boosting + vote | RMSE 2,028 ± 277, MAE 1,285, R² 0.316 | RMSE 2,204, MAE 1,140, R² 0.514 |
| | 3 | Random forest, no selection | RMSE 2,048 ± 246, MAE 1,297, R² 0.306 | RMSE 2,252, MAE 1,164, R² 0.493 |

Setups with a selection method that did not pass the rule are not ranked (oblique random forest + `kbest_f` had
ROC AUC 0.789, random forest + `rfe` had RMSE 2,011; see sections 2 and 5).

**Oblique random forest vs CatBoost** (47 candidates, no selection):

| Fold | Oblique RF | CatBoost | Difference |
|---|---|---|---|
| 1 | 0.784 | 0.790 | −0.006 |
| 2 | 0.805 | 0.803 | +0.002 |
| 3 | 0.748 | 0.739 | +0.009 |
| 4 | 0.816 | 0.811 | +0.005 |
| 5 | 0.786 | 0.787 | −0.001 |
| **Mean** | **0.788** | **0.786** | **+0.002 (3/5)** |

The model is chosen by the best mean, so the oblique random forest. The difference is small next to the variation
between folds. What it costs: a slightly larger train–validation gap (+0.059 vs +0.052), a lower recall on first
purchases (0.22 vs 0.36, 332 rows), and SHAP has to use its model-agnostic explainer (slower, approximate) instead
of the exact tree explainer.

### Final models

| | Classification | Regression |
|---|---|---|
| Model | Oblique random forest | XGBoost |
| Feature selection (in the pipeline) | None: all 50 columns | `rfe` (linear model): 38 of 50 columns |
| Settings (`config.yaml`) | 200 trees; each tree on its own random projection of the columns onto 12 directions; `max_depth 10, min_samples_leaf 24` | `n_estimators 265, learning_rate 0.063, max_depth 1, min_child_weight 52.8, subsample 0.91, colsample_bytree 0.57, reg_lambda 1.10, reg_alpha 2.09` |
| Where the settings come from | Tuning on all development rows (run 20261220_031647) | Tuning on all development rows (run 20261220_060056) |
| Decision threshold | 0.48 (median of the folds' F1-best thresholds) | – |
| Preprocessing | target encoder, robust scaler, median + KNN imputation, winsorising | same |
| Training window | All years | All years |
| Honest CV estimate (nested) | ROC AUC 0.788, F1 0.751 (honest 0.750) | RMSE 2,014, MAE 1,289, R² 0.324 |
| Train–validation gap | +0.059 | +574 |
| Locked test | ROC AUC 0.812, F1 0.787 | RMSE 2,204, MAE 1,160, R² 0.514 |
| Why | Best ROC AUC of the 11 models; no selection method passes the rule | `rfe` passes the rule; lowest RMSE of the 10 models' chosen setups |

Tuning is on in the final run and every random step is seeded, so `python main.py` repeats the same choices.
After the run, both models are refit on every labelled row, the locked rows included.

**TODO:** add the Kaggle score of the final submission (the earlier submission, hand-picked features and
threshold 0.42, scored F1 0.806 on the public leaderboard).

---

## 8. Overfitting

Every run report measures overfitting in three ways:
- the **train–validation gap** per fold: the score on the rows the model trained on, minus the score on the next
  period;
- with tuning on, the **optimism** of the tuning: the score Optuna saw on its inner folds, minus the score on the
  outer folds;
- the **locked test**: the final check on the most recent rows, never seen.

Numbers below are from the final models (nested CV, 20 Dec): oblique random forest without selection and XGBoost + rfe.

### Classification: a small gap

| Fold | Train AUC | Validation AUC | Gap |
|---|---|---|---|
| 1 | 0.799 | 0.784 | 0.015 |
| 2 | 0.827 | 0.805 | 0.022 |
| 3 | 0.834 | 0.748 | 0.086 |
| 4 | 0.905 | 0.816 | 0.089 |
| 5 | 0.867 | 0.786 | 0.081 |
| **Mean** | | **0.788** | **+0.059** |

- The model scores a little higher on the rows it trained on than on the next period (+0.06 on average), a bit
  more than CatBoost (+0.052), because its trees are deeper (depth up to 10). The validation score is the best of
  the models, so the extra fit is not hurting the next period.
- On the locked test the model reaches ROC AUC 0.812, higher than in CV. Fold 3 is a harder period rather than
  overfitting: its training score is as high as in the other folds.
- The tuning did not overfit: its inner-fold score (0.762) was lower than the outer-fold score (0.788).

### Regression: a moderate gap, explained by the noisy target

| Fold | Train RMSE | Validation RMSE | Gap |
|---|---|---|---|
| 1 | 1,309 | 2,107 | 798 |
| 2 | 1,349 | 2,174 | 825 |
| 3 | 1,339 | 1,623 | 284 |
| 4 | 1,627 | 2,157 | 530 |
| 5 | 1,576 | 2,010 | 434 |
| **Mean** | | **2,014** | **+574** |

- The gap is largest in the first two folds, which train on the fewest rows, so it comes mostly from too little
  data. The final model is trained on every labelled row.
- Spend is very noisy: a few customers spend much more than the rest, so some gap cannot be avoided. The
  validation RMSE stays far below the floor of 2,557 (predicting the mean).
- On the locked test the RMSE is higher (2,204) but R² is better (0.51 vs 0.32 in CV): the spend in that period
  is more spread out, and the model explains it well. That is not a sign of overfitting.
- Tuning was optimistic on its inner folds (1,774 vs 2,014 on the outer folds), as for every regression model; the
  nested score is the one reported.

### What we did against it
- **Regularised trees:** the oblique random forest's trees need at least 24 rows per leaf and average 200 trees;
  XGBoost regression with
  depth-1 trees, at least 53 units of weight per leaf and L1 / L2 penalties. Untuned forests had an AUC gap of about +0.2, and random forest
  regression with depth 30 had an RMSE gap of +952 or more.
- **Narrower search ranges** towards small trees, after the first tuning round showed that large trees overfit.
- **Nested CV for every reported score:** for regression Optuna's inner score was about 190–290 RMSE more
  optimistic than the outer folds for every model, so only the nested scores are reported and compared.
- **Feature selection inside the pipeline:** regression keeps 38 of 50 columns (RFE), which lowered RMSE from
  2,097 to 2,014; selecting inside each fold keeps the estimate honest.
- **Shorter training windows were rejected** partly because they raised the gap (classification +0.013 → +0.029
  with 4 years, 15 Dec, earlier hand-picked list).

---

## 9. Deployment

- `python main.py` trains both models from the raw data, assesses them and saves them in `models/`
  (`classifier.joblib`, `regressor.joblib`, `threshold.json`). `--task classification|regression|both` trains
  only one task and reuses the other's saved model; `--train-years N` overrides the training window.
- `python predict.py batch …` writes the Kaggle file and the spend file without retraining.
- `python predict.py single …` is the client interface: for one new purchase, it returns the probability of
  returning, the decision and the expected spend.

The client interface was tested with a brand-new customer (no history, not in `clientes.csv`), with a customer
who has no history but is known in `clientes.csv`, and with a returning customer.

---

## 10. Explainability

We used three methods to understand the models' predictions:
- **Permutation importance:** measures how much performance drops when a feature is shuffled across the 5 time-series CV folds.
- **SHAP:** identifies the most influential features overall and explains individual predictions.
- **LIME:** provides a second explanation for individual classification predictions.

**TODO:** the explanations below are from the earlier models (hand-picked features, CatBoost and HGB). The
oblique random forest is not a plain tree model, so SHAP uses its model-agnostic explainer. Run
`python -m src.explanation` after the final run and update this section with the new rankings and customers.

### Classification — CatBoost (earlier model)

- `purchase_count_365d` and `purchase_rate` were the most important features in both SHAP and permutation importance.
- Customer 1587 had a 25.8% probability of returning, with purchase frequency and previous purchases contributing negatively.
- Customer 4744 had a 96.7% probability of returning, with the same features contributing positively.
- LIME identified similar features, but its fidelity R² was 0.27 and 0.52, so its explanations should be interpreted with caution.

### Regression — HistGradientBoosting (earlier model)

- `spend_per_year` was the most important feature in both methods, followed by recent spending and previous purchase values.
- Customer 6421 had a predicted spend of €358, mainly reduced by annual spending and previous purchase values.
- Customer 4180 had a predicted spend of €11,330, mainly increased by annual spending, previous purchase values and recent spending.

**Conclusion.** Purchase frequency is especially important for predicting repeat purchases, while historical spending drives predicted future spending. These explanations can help the commercial team understand and prioritize customers.

Plots and rankings are saved in `results/shap/`.

---

## 11. Open-Ended — Customer Segmentation and Model Reliability

### 11.1 Customer Segmentation

**Objective.** Use model predictions to divide purchase occasions into groups and suggest commercial actions.

**Methodology.** Combined the predicted probability of returning with the predicted spending if the customer returns. Used the classification threshold (0.42) and the median predicted spending to create four segments.

**Results.** Segmented 986 purchase occasions:

| Segment | Purchases | Percentage | Commercial action |
|---|---:|---:|---|
| High Value | 486 | 49.3% | Personalized retention |
| Growth Potential | 276 | 28.0% | Cross-selling and upselling |
| At Risk | 7 | 0.7% | Reactivation campaigns |
| Low Priority | 217 | 22.0% | Automated campaigns |

**Conclusion.** Most purchase occasions belong to the High Value segment, combining high return probability with high spending potential. Only a small number are At Risk.

This segmentation helps the company prioritize commercial actions based on predicted customer behavior.

The analysis considers purchase occasions, not unique customers, and the proposed actions have not been tested.

**Outputs:** `results/open_ended/`

### 11.2 Model Reliability by Customer Type

**Objective.** Compare model performance between first-time and returning customers using out-of-fold predictions.

**Methodology.** We compared classification performance using ROC AUC and regression performance using RMSE and MAE, grouping observations by `is_first_purchase`.

**Results.**

| Customer Type | Classification ROC AUC (n) | Regression RMSE | Regression MAE | Mean Spend |
|---|---|---|---|---|
| Returning Customer | 0.785 (4,097) | €1,948.2 | €1,231.2 | €2,048.9 |
| First Purchase | 0.590 (332) | €1,558.5 | €882.8 | €1,105.4 |

**Conclusion.** The classification model performs better for returning customers (ROC AUC 0.785 vs. 0.590), suggesting that purchase history may improve predictions.

For regression, first-time customers have lower RMSE and MAE, but also lower average spending. Relative to mean spending, their MAE is higher (79.9% vs. 60.1%), indicating that lower absolute errors do not necessarily mean better relative performance.

Overall, customer history appears particularly useful for classification, while regression performance should be interpreted considering differences in spending levels and group sizes.

**Limitation.** The first-purchase group is much smaller, especially for regression (77 observations vs. 2,256 for returning customers).

**Outputs:** `results/open_ended/`

---


## Known limitations
- The ranges, features and models were compared on the same CV folds (135 tuned runs on 20 Dec, 30 on 21 Dec). The
  best of many options is slightly optimistic; the locked test is the independent check.
- Every model was compared on the 47 candidates with and without one selection method (`kbest_f` for
  classification, `rfe` for regression); all five methods were tested only on the three closest models per task.
- The encoder, scaler, imputer, outlier and training-window comparisons (20 Dec) used the earlier hand-picked lists;
  they were not repeated with the 47 candidates and the selection step.
- The classifier is much weaker for first purchases (out-of-fold AUC 0.59 on 332 rows, recall 0.22) than for
  returning customers (AUC 0.79): most features describe purchase history, which a first-time customer does not have.
- In the earliest outer fold, tuning's first inner fold trains on only 45 rows (3 days of July 2015), so the
  tuning inside that fold is noisier. The final settings come from tuning on all development
  rows, where every inner fold has at least 1,126 rows.
- LightGBM's `subsample` was in its search space but has no effect without `subsample_freq`, so its row sampling
  was not really tuned.
- The slow imputers (iterative, random forest) were compared with 20 tuning trials instead of 50.
- Results vary noticeably between folds (AUC std 0.03, RMSE std about 240), so differences below that are not
  meaningful.
