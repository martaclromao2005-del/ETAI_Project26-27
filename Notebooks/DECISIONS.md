# Decisions

What we decided at each step, the alternatives we tested and the evidence. Numbers come from the run reports in
`results/`, the scoreboard `results/runs.csv` and the notebooks in `Notebooks/` (`EDA.ipynb`,
`feature_selection.ipynb`). Every setting named here lives in `config.yaml`.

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
| Customer table `clientes.csv` (optional) | Joined on `customer_id`, left join, so no purchase is lost or duplicated. Only `commercial_region` is used (classification). `customer_since_year` is not used: tenure is already in the purchase row (`customer_tenure_days`). `street` is dropped (same information as the address) | 1,143 customers, one row each. `customer_since_year` is never later than the purchase year (0 of 6,534 rows), and the region does not change over time, so the table adds no future information |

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
0.7864 (regression unchanged). It replaced an earlier option that filled them with a "very long gap" of 3,650
days (+0.0007, 2 of 5 folds).

### Steps inside the pipeline
Everything that learns from data is part of the scikit-learn pipeline (`build_preprocessor`), so it is fitted
again on the training part of every fold and never sees validation rows.

| Step | Choice | Why | Tested? |
|---|---|---|---|
| Extreme values | Winsorising at the 1st and 99th percentile of the training rows | Keeps every customer (high spenders are real) but limits the pull of a few extreme values | Chosen from the EDA, not compared |
| Skewed money columns | `log1p` before scaling (`log_features`) | Shipping, discounts and purchase values are strongly right-skewed | Chosen from the EDA |
| Scaling | `RobustScaler` (median and IQR) | Not pulled by outliers; matters for the linear models and the KNN imputer, not for trees | Not compared: all runs use it |
| Numeric gaps | Median | Simple and robust | Alternatives implemented (mean, KNN, iterative, random-forest imputation) |
| Spend columns' gaps | KNN imputation, 5 neighbours (`knn_features`) | A missing spend is filled from customers with similar purchase history | Chosen from the EDA |
| Column with no value in a fold | Filled with 0 (`keep_empty_features`) | In the earliest tuning fold `overdue_ratio` is empty; every fold keeps the same columns | Scores unchanged |
| Categorical gaps | Own category "missing" | Missingness is informative | — |
| Categories | Target encoding with 5 internal folds | High cardinality (`transport_method` about 80 levels); one-hot would add dozens of sparse columns. Internal folds stop a row from seeing its own label | Not compared: all runs use it |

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
- **Effect on the final models:** small. Tree models (CatBoost, HGB) split on the order of the values, and capping
  only merges the top 1% into one value. It matters more for the linear models and for the distances of the KNN
  imputer, where one extreme value would dominate.

### Feature selection
Done in `Notebooks/feature_selection.ipynb`, on the development folds only, with the model fixed so that only the
features change. Each candidate is compared with its reference on the same folds with the corrected paired
t-test (Nadeau & Bengio, 2003).

**Classification** (ROC AUC):

| Step | Columns | ROC AUC | Folds better |
|---|---|---|---|
| Starting list | 32 | 0.7795 | – |
| + engineered groups that helped alone (overdue ratio, frequency and monetary ratios, basket, month, day of week) | 44 | 0.7823 | 3/5 |
| Location: `commercial_region` (about 30 levels) instead of `postal_area` (about 190) | 44 | 0.7827 | 4/5 |
| − columns no better than a random-noise column in permutation importance | 26 | 0.7854 | – |
| `recency_score` / `purchase_rate` instead of the raw columns | – | 0.7839 → 0.7864 | – |
| − 6 engineered columns with no effect or no clear meaning (final list) | 33 | 0.7866 → 0.7877 | 5/5 |

**Regression** (RMSE, lower is better):

| Step | Columns | RMSE | Folds better |
|---|---|---|---|
| Starting list | 32 | 2,187 | – |
| + groups that lowered RMSE alone (basket, month, day of week, `spend_per_year`) | 40 | 2,066 | 5/5 |
| − columns no better than the noise column | 17 | 1,939 | 5/5 |
| − the three categorical columns (leave-one-group-out) | 14 | 1,955 → 1,927 | 4/5 (p = 0.38) |

- `purchase_month` alone lowered RMSE by 74 and `spend_per_year` by 57 (5 of 5 folds each).
- No location column helped regression.
- With about 2,800 returning customers and a very noisy target, fewer columns fit less noise, so the two tasks
  use different lists (`preprocessing.features.classification` / `.regression`).

An automatic selector (`VoteSelector`: keeps the features chosen by at least 2 of a random forest, gradient
boosting and an L1 model) is implemented inside the pipeline and can be switched on per task
(`feature_selection.enabled`). It is off: the lists above were already chosen feature by feature with paired
tests, and the selector runs on top of them.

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
folds, models, tuning, feature selection), so a run with the same data and settings should give the same results.
**TODO:** confirm by running `python main.py` twice with the final config and comparing `submission.csv`.

---

## 4. Classification: will the customer return within 90 days?

### Metrics and decision threshold
- **ROC AUC** is used to choose models and settings. It measures how well the model ranks returners above
  non-returners and does not depend on the threshold, so it is stable across folds.
- **F1** is reported because Kaggle scores it, together with average precision and accuracy.
- **Decision threshold: 0.42.** F1 rewards catching returners, and about 55–60% of customers return, so the best
  cut is below 0.5. In the nested-CV run of the final model, the F1-best threshold of each fold was 0.46, 0.43,
  0.39, 0.42 and 0.41; we use their median.
  - F1 out-of-fold: 0.741 at 0.5, **0.753 at 0.42**.
  - Honest F1, with each fold's threshold chosen on the other four folds: **0.753**, so choosing the threshold on
    the same folds does not inflate F1.
  - Locked test: 0.767 at 0.5, **0.795 at 0.42**.
- The threshold is frozen in `config.yaml` together with the model settings. With tuning off, recomputing it
  (`threshold: "auto"`) would use out-of-fold predictions of settings already chosen on those folds, which gave
  0.46 and a lower locked-test F1 (0.778).

### Models compared

All 11 algorithms were run on 11–12 Dec 2026 with the same features, the same 5 folds and tuning on (nested CV).
Run reports: `results/run_classification_<run>.txt`.

| Model | ROC AUC (nested CV, mean ± std) | F1 (out-of-fold) | Threshold | Train–val gap | ROC AUC, settings before tuning | Locked test ROC AUC / F1 |
|---|---|---|---|---|---|---|
| Random forest | 0.786 ± 0.026 | 0.752 | 0.42 | +0.049 | 0.765 | 0.810 / 0.777 |
| **CatBoost** | **0.786 ± 0.029** | **0.753** | 0.42 | **+0.013** | 0.765 | 0.816 / 0.795 |
| Oblique random forest | 0.785 ± 0.027 | 0.753 | 0.49 | +0.058 | 0.775 | 0.811 / 0.780 |
| XGBoost | 0.784 ± 0.030 | 0.750 | 0.41 | +0.022 | 0.763 | 0.814 / 0.786 |
| HistGradientBoosting | 0.781 ± 0.031 | 0.747 | 0.43 | +0.024 | 0.786* | 0.813 / 0.788 |
| Logistic regression | 0.781 ± 0.032 | 0.745 | 0.41 | −0.009 | 0.777 | 0.807 / 0.786 |
| Gradient boosting | 0.781 ± 0.031 | 0.749 | 0.41 | +0.024 | 0.754 | 0.808 / 0.746 |
| LightGBM | 0.780 ± 0.033 | 0.747 | 0.45 | +0.062 | 0.748 | 0.808 / 0.789 |
| AdaBoost | 0.779 ± 0.029 | 0.746 | 0.45 | −0.009 | 0.777 | 0.814 / 0.780 |
| Naive Bayes | 0.776 ± 0.023 | 0.739 | 0.07 | −0.046 | 0.770 | 0.791 / 0.773 |
| Decision tree | 0.748 ± 0.040 | 0.734 | 0.31 | +0.030 | 0.591 | 0.783 / 0.767 |
| *Floors* | *0.500* | *0.711 (all predicted to return)* | | | | *0.500 / 0.746* |

\* HGB's settings before tuning came from an earlier tuning run on the same folds, so 0.786 is optimistic; the
other models started from library-style starting values.

- Tuning raised ROC AUC for 10 of 11 models; it helped most where the starting values overfit (decision tree
  0.591 → 0.748, gradient boosting 0.754 → 0.781).
- Naive Bayes needs a threshold of 0.07: its probabilities are pushed towards 0 and 1, so they are not usable as
  probabilities.
- The locked test was used only to confirm the choice, never to make it.

### Random forest vs CatBoost

The two best models are tied on ROC AUC:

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

Both generalise equally well, but CatBoost does it with a much smaller model whose training score is almost the
same as its validation score, so it is the safer choice for the later Kaggle period. The locked test agreed
(ROC AUC 0.816 vs 0.810, F1 0.795 vs 0.777).

### Tuning
Optuna, 50 trials, scored on 3 inner time-ordered folds. It runs inside each outer fold (nested CV), so the
reported score is never measured on rows that chose the settings.
Search ranges were narrowed after a first round with wide ranges (28–29 Nov): every model preferred small,
regularised settings, and the ones that chose large trees overfit. For example, random forest regression with
depth 30 had a train–validation gap of +952 RMSE. A leaf needs at least about 20 rows, so it is never built on one
customer's purchases. Ranges whose best value sat on an edge were widened instead.
For the final run, the settings Optuna chose are written into `config.yaml` and tuning is switched off, so the
run is fast and reproducible. Every model's tuned settings are kept there, ready to swap in; setting
`tuning.enabled` to true repeats the search.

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
  under-predicts the large spenders: RMSE 2,178 vs 1,947.
- **RMSE chooses the model; MAE and R² are reported.** RMSE weighs large errors more, and the large spenders
  are the customers the commercial team most needs to get right. MAE gives the typical error in euros, and R²
  the share of the variation explained; together the three are what the brief asks for on the test set.

### Models compared

Run on 11–12 Dec 2026 with the same features and folds. EUR, CV on the 2,799 development returners; lower RMSE
and MAE are better. Run reports: `results/run_regression_<run>.txt`.

| Model | RMSE (CV, mean ± std) | MAE | R² | Train–val gap (RMSE) | RMSE, settings before tuning | Locked test RMSE / MAE / R² |
|---|---|---|---|---|---|---|
| **HistGradientBoosting, fixed settings** | **1,925 ± 239** | **1,220** | **0.383** | +538 | – | 2,317 / 1,193 / 0.463 |
| HistGradientBoosting, tuned (nested) | 1,947 ± 263 | 1,222 | 0.369 | +637 | 1,925 | 2,338 / 1,209 / 0.453 |
| Gradient boosting | 1,954 ± 260 | 1,236 | 0.361 | +576 | 2,019 | 2,268 / 1,216 / 0.485 |
| XGBoost | 1,961 ± 253 | 1,229 | 0.357 | +630 | 2,080 | 2,241 / 1,175 / 0.497 |
| Oblique random forest | 1,969 ± 259 | 1,227 | 0.352 | +706 | 1,972 | 2,347 / 1,193 / 0.449 |
| Random forest | 1,981 ± 258 | 1,229 | 0.350 | +655 | 2,000 | 2,299 / 1,156 / 0.471 |
| LightGBM | 1,984 ± 272 | 1,252 | 0.338 | +736 | 2,036 | 2,276 / 1,195 / 0.482 |
| CatBoost | 2,000 ± 304 | 1,242 | 0.332 | +832 | 2,008 | 2,239 / 1,169 / 0.498 |
| AdaBoost | 2,106 ± 225 | 1,449 | 0.263 | +664 | 2,307 | 2,285 / 1,317 / 0.477 |
| Decision tree | 2,116 ± 242 | 1,320 | 0.259 | +569 | 2,593 | 2,393 / 1,274 / 0.427 |
| *Floor (training mean)* | *2,557* | | | | | |

All rows except the first are tuned with nested CV. Ridge was only run with the earlier feature list
(29 Nov: RMSE 2,369, the worst of all), as the linear baseline.

- HGB is best on all three CV metrics, with or without tuning.
- The untuned decision tree (no depth limit) memorises its training rows: gap +2,593, validation RMSE 2,593,
  worse than the floor.
- On the locked test CatBoost and XGBoost have a lower RMSE than HGB. We still choose by CV: differences of
  about ±50–100 RMSE on 506 customers are within the noise, and choosing on the locked test would turn it into
  a tuning set.

**Final model:** HistGradientBoosting with the fixed settings (`max_iter 86, learning_rate 0.085,
max_leaf_nodes 4, min_samples_leaf 59, l2_regularization 0.01`), from the 28 Nov tuning run. Its 1,925 is
slightly optimistic, because those settings were chosen on the same folds; the honest estimate of the tuning
procedure is the nested 1,947. Locked test (506 returning customers): RMSE 2,317, MAE 1,193, R² 0.46.

---

## 6. Tested and not adopted

Every option below is still in the code and can be switched on in `config.yaml`, so each test can be repeated.

| Test | Task | Result | Decision |
|---|---|---|---|
| Log-transformed spend target (`log_target`) | Regression | RMSE 2,178 vs 1,947: converting back from the log gives roughly the median and under-predicts large spenders | Off |
| Recency weights: recent purchases count more, weight halves every 4 / 2 / 1 years (`recency_weights`) | Regression | RMSE 1,941 / 1,943 / 1,967 vs 1,925 without | Off |
| Sliding training window: train only on the last 4 or 6 years, in the folds and in the final model (`cv.max_train_years`, 15 Dec) | Classification | Nested ROC AUC 0.785 (4 y) / 0.785 (6 y) vs 0.786 (all years); honest F1 0.747 / 0.751 vs 0.753; train–val gap +0.029 / +0.023 vs +0.013; locked test F1 0.784 / 0.789 vs 0.795 | All years |
| Same | Regression | Fixed settings: RMSE 1,958 (4 y) / 1,928 (6 y) vs 1,925 (all years). Tuned (nested): 1,988 / 1,936 vs 1,947. Locked test RMSE 2,255 (4 y) was lower, but the locked test is not used to choose | All years |
| Re-tuning the regression model (11 and 15 Dec) | Regression | Nested RMSE 1,947 vs 1,925 with the fixed settings; tuning was about 200 RMSE optimistic on its inner folds for every model | Fixed settings |
| Correcting the mean bias of the spend predictions | Regression | Gain below 1% | Not used |
| "Very long gap" fill (3,650 days) for customers without history | Classification | +0.0007 ROC AUC, 2 of 5 folds | Replaced by `recency_score` / `purchase_rate` |
| `postal_area`, `island`, domestic flag or no location | Classification | All below `commercial_region` | `commercial_region` |
| Any location column | Regression | None lowered RMSE | No location |
| `is_first_purchase`, `has_shipping`, `has_discount`, `margin_rate`, `purchases_per_year`, ratio columns, `purchase_dayofweek` | Classification | No gain (identical score, or no better than noise); removing the 6 engineered ones raised ROC AUC 0.7866 → 0.7877 | Dropped |
| Categorical columns (`payment_type`, `transport_method`, `document_series`) | Regression | RMSE 1,955 with them, 1,927 without (4 of 5 folds) | Dropped |
| Automatic feature selection (`VoteSelector`) | Both | Implemented and tunable (`select__min_votes`) | Off; selection done in the notebook |

---

## 7. Best and final models

### The three best models per task (cross-validation)

| Task | Rank | Model | CV score | Locked test |
|---|---|---|---|---|
| Classification | 1 | CatBoost | ROC AUC 0.786 ± 0.029, F1 0.753 | ROC AUC 0.816, F1 0.795 |
| | 1 (tie) | Random forest | ROC AUC 0.786 ± 0.026, F1 0.752 | ROC AUC 0.810, F1 0.777 |
| | 3 | Oblique random forest | ROC AUC 0.785 ± 0.027, F1 0.753 | ROC AUC 0.811, F1 0.780 |
| Regression | 1 | HistGradientBoosting | RMSE 1,925 ± 239, MAE 1,220, R² 0.383 | RMSE 2,317, MAE 1,193, R² 0.463 |
| | 2 | Gradient boosting | RMSE 1,954 ± 260, MAE 1,236, R² 0.361 | RMSE 2,268, MAE 1,216, R² 0.485 |
| | 3 | XGBoost | RMSE 1,961 ± 253, MAE 1,229, R² 0.357 | RMSE 2,241, MAE 1,175, R² 0.497 |

### Final models

| | Classification | Regression |
|---|---|---|
| Model | CatBoost | HistGradientBoosting |
| Settings (`config.yaml`) | `iterations 122, learning_rate 0.0196, depth 4, l2_leaf_reg 7.39` | `max_iter 86, learning_rate 0.085, max_leaf_nodes 4, min_samples_leaf 59, l2_regularization 0.01` |
| Where the settings come from | Nested-CV tuning, 12 Dec 2026 | Tuning run of 28 Nov 2026 |
| Decision threshold | 0.42 (frozen) | – |
| Training window | All years | All years |
| Honest CV estimate | ROC AUC 0.786, F1 0.753 | RMSE 1,947 (nested); 1,925 with the fixed settings |
| Train–validation gap | +0.013 | +538 |
| Locked test | ROC AUC 0.816, F1 0.795 | RMSE 2,317, MAE 1,193, R² 0.463 |
| Why | Tied with random forest on ROC AUC; best F1, much smaller gap and model | Best on RMSE, MAE and R²; tuning did not beat these settings |

The settings and the threshold are frozen in `config.yaml` and tuning is off in the final run, so
`python main.py` is fast and reproducible. After the run, both models are refit on every labelled row, the
locked rows included.

**TODO:** add the Kaggle score of the final submission (the earlier submission at threshold 0.42 scored F1 0.806
on the public leaderboard).

---

## 8. Overfitting

Every run report measures overfitting in three ways:
- the **train–validation gap** per fold: the score on the rows the model trained on, minus the score on the next
  period;
- with tuning on, the **optimism** of the tuning: the score Optuna saw on its inner folds, minus the score on the
  outer folds;
- the **locked test**: the final check on the most recent rows, never seen.

Numbers below are from the final models: CatBoost (nested CV, 12 Dec) and HGB regression (fixed settings).

### Classification: no meaningful overfitting

| Fold | Train AUC | Validation AUC | Gap |
|---|---|---|---|
| 1 | 0.796 | 0.783 | 0.013 |
| 2 | 0.807 | 0.791 | 0.016 |
| 3 | 0.794 | 0.740 | 0.054 |
| 4 | 0.800 | 0.818 | −0.018 |
| 5 | 0.796 | 0.797 | −0.001 |
| **Mean** | | **0.786** | **+0.013** |

The model scores almost the same on the rows it trained on and on the next period. On the locked test it reaches
AUC 0.816, higher than in CV. Fold 3 is a harder period for the model rather than overfitting: its training
score is as high as in the other folds.
With CatBoost's starting values (`iterations 300, depth 6`) the gap was +0.164 (train AUC 0.91–0.96): tuning
chose shallower trees and fewer iterations, which removed the gap and raised validation AUC from 0.765 to 0.786.
The tuning itself did not overfit: its inner-fold score (0.756) was lower than the outer-fold score (0.786).

### Regression: a moderate gap, explained by the noisy target

| Fold | Train RMSE | Validation RMSE | Gap |
|---|---|---|---|
| 1 | 1,172 | 2,006 | 833 |
| 2 | 1,350 | 2,151 | 801 |
| 3 | 1,440 | 1,517 | 77 |
| 4 | 1,467 | 1,985 | 518 |
| 5 | 1,507 | 1,966 | 459 |
| **Mean** | | **1,925** | **+538** |

- The gap shrinks as the training set grows (833 in fold 1, 459 in fold 5), so it comes mostly from too little
  data. The final model is trained on every labelled row.
- Spend is very noisy: a few customers spend much more than the rest, so some gap cannot be avoided. The
  validation RMSE stays far below the floor of 2,557 (predicting the mean).
- On the locked test the RMSE is higher (2,317) but R² is better (0.46 vs 0.38 in CV): the spend in that period
  is more spread out, and the model explains it as well as before. That is not a sign of overfitting.

### What we did against it
- **Small, regularised trees:** CatBoost with depth 4 and a strong L2 penalty; HGB regression with at most 4
  leaves and at least 59 customers per leaf. Untuned forests had an AUC gap of about +0.2, and random forest
  regression with depth 30 had an RMSE gap of +952 or more.
- **Narrower search ranges** towards small trees, after the first tuning round showed that large trees overfit.
- **No re-tuning of the regression model:** for regression Optuna overfit its inner folds. Its inner score was
  about 190–290 RMSE more optimistic than the outer folds for every model, and tuned HGB (1,947) did not beat the
  fixed settings (1,925).
- **Fewer features for regression:** 14 instead of 32, so there is less noise to fit.
- **Shorter training windows were rejected** partly because they raised the gap (classification +0.013 → +0.029
  with 4 years).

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

### Classification — CatBoost

- `purchase_count_365d` and `purchase_rate` were the most important features in both SHAP and permutation importance.
- Customer 1587 had a 25.8% probability of returning, with purchase frequency and previous purchases contributing negatively.
- Customer 4744 had a 96.7% probability of returning, with the same features contributing positively.
- LIME identified similar features, but its fidelity R² was 0.27 and 0.52, so its explanations should be interpreted with caution.

### Regression — HistGradientBoosting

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
- The ranges, features and models were compared on the same CV folds. The locked test is the independent check.
- The fixed settings of the final HGB regression model come from an earlier tuning run on those same folds, so
  its CV RMSE (1,925) is slightly optimistic; the nested estimate is 1,947.
- The classifier is much weaker for first purchases (out-of-fold AUC 0.58 on 332 rows) than for returning
  customers (0.78): most features describe purchase history, which a first-time customer does not have.
- In the earliest outer fold, tuning's first inner fold trains on only 45 rows (3 days of July 2015), so the
  tuning inside that fold is noisier. The final settings come from tuning on all development rows, where every
  inner fold has at least 1,126 rows. A larger first training block would remove this, at the cost of smaller
  validation blocks.
- LightGBM's `subsample` was in its search space but has no effect without `subsample_freq`, so its row sampling
  was not really tuned.
- The encoder (target) and scaler (robust) were chosen by reasoning, not compared in runs.
- Results vary noticeably between folds (AUC std 0.03, RMSE std about 240), so differences below that are not
  meaningful.
