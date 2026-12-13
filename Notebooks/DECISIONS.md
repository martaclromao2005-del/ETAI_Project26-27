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
Search ranges were narrowed after a first round with wide ranges: every model preferred small, regularised
settings, and the ones that chose large trees overfit. For example, random forest regression with depth 30 had
a train–validation gap of +952 RMSE. A leaf needs at least about 20 rows, so it is never built on one customer's
purchases. Ranges whose best value sat on an edge were widened instead.
For the final run, the settings Optuna chose are written into `config.yaml` and tuning is switched off, so the
run is fast and reproducible. Every model's tuned settings are kept there, ready to swap in.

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

### Tested and not adopted
- **Weighting recent purchases more:** RMSE 1,941–1,967 vs 1,925 without. The option is in the config, off.
- **Correcting the mean bias of the predictions:** gain below 1%.

---

## 5. Best and final models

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
| Decision threshold | 0.42 | – |
| Honest CV estimate | ROC AUC 0.786, F1 0.753 | RMSE 1,947 (nested); 1,925 with the fixed settings |
| Train–validation gap | +0.013 | +538 |
| Locked test | ROC AUC 0.816, F1 0.795 | RMSE 2,317, MAE 1,193, R² 0.463 |
| Why | Tied with random forest on ROC AUC; best F1, much smaller gap and model | Best on RMSE, MAE and R²; tuning did not beat these settings |

The settings are frozen in `config.yaml` and tuning is off in the final run, so `python main.py` is fast and
reproducible. Setting `tuning.enabled` to true repeats the search.

---

## 6. Overfitting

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

---

## 7. Deployment

- `python main.py` trains both models from the raw data, assesses them and saves them in `models/`.
- `python predict.py batch …` writes the Kaggle file and the spend file without retraining.
- `python predict.py single …` is the client interface: for one new purchase, it returns the probability of
  returning, the decision and the expected spend.

The client interface was tested with a brand-new customer (no history, not in `clientes.csv`), with a customer
who has no history but is known in `clientes.csv`, and with a returning customer.

---

## 8. Explainability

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

## Known limitations
- The ranges, features and models were compared on the same CV folds. The locked test is the independent check.
- The fixed settings of the final HGB regression model come from an earlier tuning run on those same folds, so
  its CV RMSE (1,925) is slightly optimistic; the nested estimate is 1,947.
- The classifier is much weaker for first purchases (out-of-fold AUC 0.58 on 332 rows) than for returning
  customers (0.78): most features describe purchase history, which a first-time customer does not have.
- Results vary noticeably between folds (AUC std 0.03, RMSE std about 240), so differences below that are not
  meaningful.
