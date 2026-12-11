# Decisions

What we decided at each step, the alternatives we tested and the evidence. Numbers come from the run reports in
`results/` and the notebooks in `Notebooks/`. Every setting named here lives in `config.yaml`.

> DRAFT. Items marked **TODO** still need a decision or a check.

---

## 1. Data cleaning

All cleaning rules are fixed rules: they learn nothing from the data. They are applied the same way to the
training file and the Kaggle file (`prepare_dataset` in `src/preprocessing.py`).

| Problem found | Decision | Evidence / count |
|---|---|---|
| Rows that are almost empty (≥ 70% of columns missing; only the targets are filled) | Dropped, training file only | 65 rows |
| Duplicate rows and repeated IDs | Checked and dropped if found | 0 found |
| Placeholder values of 1e9 in `prior_mean_purchase_value` and `spend_365d` | Set to missing (upper limit 10 million) | EDA |
| Negative values in counts, gaps, spend and tenure | Set to missing | EDA |
| Values that break a logical order: `spend_180d` ≤ `spend_365d`, `spend_365d` ≤ `prior_total_spend`, `prior_min` ≤ `prior_mean` ≤ `prior_max` | The wrong value is set to missing (1-cent tolerance for rounding) | `spend_365d` > total history: 39 rows in train, 7 in Kaggle |
| Missing values that can be recalculated exactly | Recalculated: mean value = total ÷ count; mean gap and days since last purchase from tenure and count | Formulas in `repair_history_gaps` |
| Values that cannot exist yet (no past purchase, so no mean, minimum or maximum) | Set to 0, not imputed | `fill_structural_gaps` |
| Category labels with a repeated prefix ("Maybe Tomorrow Payment 7") | Kept only the code ("7") | 6 columns |
| `random_noise` | Dropped: no relationship with either target | EDA, feature selection notebook |
| Empty, identifier or almost-constant columns (`customer_type`, `company_name`, `address`, `warehouse`, `commercial_zone`, `country_or_region`) and repeated location columns | Dropped | > 95% one value, or redundant |

Rows are never removed from the Kaggle file: every row needs a prediction.

**TODO:** add the 2–3 main EDA insights, with links to the cells in `Notebooks/EDA.ipynb`.

---

## 2. How we assess models

**Locked test set.** The latest 15% of the labelled rows (by date) are set aside and used once, at the end of
each run. They are never used to fit, tune or choose anything. Rows less than 90 days before that period are
removed, because their 90-day answer window would overlap it.
Result: 5,312 development rows and 988 locked rows for classification; 2,799 and 506 for regression.

**Cross-validation on the development rows.** We use 5 folds in time order: each fold trains on the past and
validates on the next period, with an expanding training window. Rows are only used for training if their
90-day answer window ends before the validation period starts (the 90-day gap).
Why not random K-fold: the Kaggle rows are strictly later than the training rows, and one customer appears in
many rows. Random folds would let the model learn from a customer's future purchases.

**Preprocessing inside the folds.** Everything that learns from data (capping extremes, scaling, imputation,
target encoding) is part of the model pipeline. It is fitted again on the training part of every fold, so
validation rows never influence it.

**Baselines.** Every run reports a floor to beat:
- classification: AUC 0.50, and F1 0.711 when everyone is predicted to return;
- regression: RMSE 2,557 when every customer is predicted the training mean.

---

## 3. Classification: will the customer return within 90 days?

### Metrics  SEE THIS TEXT
- **ROC AUC** is used to choose models and settings. It does not depend on the decision threshold.
- **F1** is reported because Kaggle scores it.
- **Decision threshold.** We use 0.42 instead of 0.5. For each CV fold we find the threshold with the best F1,
  then take the median of the 5 values. The values per fold were 0.30, 0.43, 0.42, 0.46, 0.42, so the choice is
  stable. F1 went from 0.741 to 0.753 in CV and from 0.774 to 0.782 on the locked test.
  The CV F1 is slightly optimistic, because the same folds chose the threshold. The locked-test F1 is not.

### Features (33 columns)
Chosen in `Notebooks/feature_selection.ipynb`: feature groups were added one at a time, then each feature was
checked with permutation importance against a pure-noise column. Features no better than noise were dropped.
Main engineered features:
- `recency_score` = 90 / (90 + days since last purchase), 0 for a first purchase;
- `purchase_rate` = 90 / (90 + mean gap between purchases), 0 with fewer than 2 past purchases;
- `overdue_ratio` = days since last purchase ÷ the customer's usual gap;
- `discount_rate`, `purchase_month`.

These replace the raw recency and gap columns, which have no value for customers without history.
Removing 6 weaker engineered features raised AUC from 0.7866 to 0.7877 (better in 5 of 5 folds).
An automatic selector (`VoteSelector`) is implemented but off: the selection by hand gave better results.

**TODO:** confirm the final AUC numbers of the feature selection notebook.

### Models compared (cross-validation AUC, mean ± std over 5 folds)

| Model | AUC | F1 |
|---|---|---|
| HistGradientBoosting (fixed settings) | 0.786 ± 0.029 | 0.753 |
| CatBoost (tuned, nested) | 0.786 ± 0.029 | 0.753 |
| Oblique random forest (tuned, nested) | 0.785 ± 0.027 | 0.753 |
| LightGBM (tuned, nested) | 0.780 ± 0.033 | 0.747 |

First round with the earlier feature list (28–29 Nov): oblique random forest 0.784, XGBoost 0.782, logistic
regression 0.782, AdaBoost 0.778, gradient boosting 0.777, naive Bayes 0.776, decision tree 0.744.

The top three are tied: the differences are far smaller than the variation between folds.

**Final model. TODO: decide between HGB and CatBoost.** HGB's fixed settings were chosen by an earlier tuning
run on the same folds, so its 0.786 is slightly optimistic. CatBoost's 0.786 comes from nested CV, which is fully
honest.
Locked test (HGB): AUC 0.813, F1 0.782.

### Tuning
Optuna, 50 trials, scored on 3 inner time-ordered folds. It runs inside each outer fold (nested CV), so the
reported score is never measured on rows that chose the settings.
Search ranges were narrowed after a first round with wide ranges: every model preferred small, regularised
settings, and the ones that chose large trees overfit. For example, random forest regression with depth 30 had
a train–validation gap of +952 RMSE. A leaf needs at least about 20 rows, so it is never built on one customer's
purchases. Ranges whose best value sat on an edge were widened instead.
Tuning is now off for the final runs: on unseen folds it did not beat the fixed settings (HGB regression: tuned
1,942–1,947 RMSE vs 1,925 with fixed settings).

---

## 4. Regression: how much will a returning customer spend?

### Approach
- **Trained only on customers who returned** and have a recorded spend. The spend is defined only for them, and
  the brief grades it on customers who actually returned. 196 rows marked "returned" have no spend and are
  excluded.
- **Coherence with the classifier.** The spend is predicted for every row, but reported only for rows the
  classifier predicts will return. Negative predictions are set to 0. The full prediction file also gives
  `expected_spend` = probability of returning × predicted spend.
- **Target in euros, not log.** Predicting log(spend) came out close to the median and too low: RMSE 2,178 vs
  1,947.

### Features (14 columns)
With only about 2,800 returning customers and a very noisy target, fewer columns gave better results: RMSE
1,939 vs 2,187 with the older list of 32 columns. Removing the three categorical columns improved it to 1,927
(better in 4 of 5 folds). Main features: `spend_per_year`, `purchase_month` (seasonality), `spend_90d`, and
past purchase values.

### Models compared (CV RMSE in EUR, lower is better)

| Model | RMSE |
|---|---|
| HistGradientBoosting (fixed settings) | 1,925 ± 239 |
| Oblique random forest (tuned) | 1,969 ± 259 |
| LightGBM (tuned) | 1,984 ± 272 |
| CatBoost (tuned) | 2,000 ± 304 |

First round with the earlier feature list: gradient boosting 1,985, XGBoost 1,989, random forest 2,012,
decision tree 2,099, AdaBoost 2,159, ridge 2,369.

**Final model:** HistGradientBoosting. CV: RMSE 1,925, MAE 1,220, R² 0.38.
Locked test (506 returning customers): RMSE 2,317, MAE 1,193, R² 0.46.

### Tested and not adopted
- **Weighting recent purchases more:** RMSE 1,941–1,967 vs 1,925 without. The option is in the config, off.
- **Correcting the mean bias of the predictions:** gain below 1%.

---

## 5. Deployment

- `python main.py` trains both models from the raw data, assesses them and saves them in `models/`.
- `python predict.py batch …` writes the Kaggle file and the spend file without retraining.
- `python predict.py single …` is the client interface: for one new purchase, it returns the probability of
  returning, the decision and the expected spend.

**TODO:** check that the client interface works for a brand-new customer (no history, not in `clientes.csv`)
and for a returning one.

---

## 6. Explainability

**TODO:** SHAP for both models: global importance and direction, plus explanations for individual customers.

---

## Known limitations
- The ranges, features and models were compared on the same CV folds. The locked test is the independent check.
- The fixed settings of the final HGB models come from an earlier tuning run on those same folds.
- Results vary noticeably between folds (AUC std 0.03, RMSE std about 240), so differences below that are not
  meaningful.
