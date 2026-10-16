# Dataset -- Everything & Then Some (Repeat Purchase & Spend)

## The problem

Everything & Then Some, Ltd. is a diversified wholesale company supplying
businesses and specialist retailers with tools and hardware, lighting,
automotive care, household goods and other specialist product lines. Its
customers have very different purchasing patterns, which makes
repeat-purchase behaviour hard to anticipate. The company wants to use its
historical sales data to target commercial actions: customers unlikely to
return can be offered incentives, while customers expected to spend the most
can be prioritised for retention and dedicated account management.

Each row in this dataset is one **purchase occasion**: the totals, taxes,
shipping, discounts and cost of the current purchase, a set of categorical
descriptors (payment, salesperson, zone, transport, warehouse, document
series), and the customer's purchase history *up to that moment* (recency,
tenure, prior counts and spend, rolling 30/90/180/365-day activity). The
targets describe what the customer did in the 90 days after the purchase.

**Tasks for this project+:**

1. **Classification** -- predict `repeat_purchase_90d`: will this customer make
   another purchase within 90 days of the current one?
2. **Regression** -- for customers predicted to return, predict
   `spend_next_90d`: how much (EUR) will they spend in that period?

The two predictions must be coherent (the regression is only meaningful for
returning customers), and both must work for any new purchase at the moment it
happens.

Before any modelling: look at the data first. It comes from a real
transactional system and has data-quality quirks (missing blocks, sentinel
values, negative values where none should exist, redacted categories) -- don't
assume every column is clean just because it loads without error. See
[Known data issues](#known-data-issues-from-initial-profiling).

## Files

| file | rows | columns | description |
|------|------|---------|-------------|
| `train.csv` | 6,534 | 40 | historical purchase occasions with both targets |
| `test.csv` | 986 | 38 | later purchase occasions, same predictors, no targets |
| `clientes.csv` | 1,143 | 13 | optional customer-level table, joined on `customer_id` |
| `sample_submission.csv` | 986 | 2 | required Kaggle submission format (`ID`, `repeat_purchase_90d`) |

**Temporal split.** `train.csv` covers purchases from 2015-07-11 to 2025-02-15;
`test.csv` covers 2025-05-24 to 2026-10-06. Test is strictly *later* than train,
so validation should be temporal (not random K-fold). Rows in `train.csv` are
not sorted by date.

**Customers.** 610 distinct customers in train (about 10.7 purchases each on
average, max 277), 206 in test, of which 184 also appear in train. Every
`customer_id` in train and test is present in `clientes.csv`.

## Data dictionary

### Identifiers and targets

| column | type | description | notable values |
|--------|------|-------------|----------------|
| `ID` | identifier | unique modelling-row and Kaggle submission identifier | not a model feature |
| `customer_id` | identifier | anonymised customer id; join key for `clientes.csv` | not a model feature as such; useful for joins and grouped validation |
| `repeat_purchase_90d` | binary | **classification target** -- 1 if the customer purchases again within 90 days, else 0 | train only; 3,654 ones (55.9%), 2,880 zeros |
| `spend_next_90d` | numeric (EUR) | **regression target** -- total paid in the customer's later purchases within 90 days after the current one | train only; empty when no return; never use as a classification feature |
| `purchase_date` | date | anonymised purchase date; temporal order and intervals are preserved | basis for temporal validation |

### Current purchase -- monetary values

| column | type | description | notable values |
|--------|------|-------------|----------------|
| `Total a Pagar` | numeric | total payable | min 0.93, max ~22,297 |
| `Total Bruto` | numeric | gross total | |
| `Total Liquido` | numeric | net total | |
| `Total Imp_` | numeric | total tax | 0 to ~4,169 |
| `Total Portes` | numeric | total shipping | 0 to ~181 |
| `Total Desc_ Global` | numeric | total global discount | |
| `Total Desc_ Linha` | numeric | total line-level discount | |
| `Custo` | numeric | cost of the goods | |

### Current purchase -- details

| column | type | description | notable values |
|--------|------|-------------|----------------|
| `N_ Detalhes` | numeric | number of detail lines in the purchase occasion | 1 to 423 |
| `invoice_count_current_purchase` | numeric | number of invoices in the purchase occasion | 1 to 5 |

### Current purchase -- categoricals

All category labels are anonymised.

| column | type | description | notable values |
|--------|------|-------------|----------------|
| `payment_type` | categorical | payment terms | 9 levels, dominated by `Maybe Tomorrow Payment 7` (~70%) |
| `salesperson` | categorical | salesperson | 9 levels, `VLOOKUP Master 1` ~62% |
| `commercial_zone` | categorical | commercial zone | 5 levels in train, `Decorative Dashboard Zone 4` ~96%; two levels appear only once |
| `transport_method` | categorical | transport / delivery method | 80 levels (high cardinality) |
| `warehouse` | categorical | warehouse | 2 levels, `Final Excel Warehouse 1` ~96% |
| `document_series` | categorical | document series | 3 levels (`Ctrl Z Series 1/2/3`) |

### Customer history (computed at purchase time)

| column | type | description | notable values |
|--------|------|-------------|----------------|
| `days_since_previous_purchase` | numeric | recency: days since the customer's previous purchase | missing for first purchases; negative values present |
| `customer_tenure_days` | numeric | days since the customer's first purchase | 0 to 3,506 |
| `prior_purchase_count` | numeric | number of earlier purchases | 0 to 276 |
| `prior_total_spend` | numeric | cumulative earlier spend | up to ~247,865 |
| `prior_mean_purchase_value` | numeric | mean value of earlier purchases | missing for first purchases; contains sentinel and negative values |
| `prior_std_purchase_value` | numeric | std of earlier purchase values | missing when fewer than 2 prior purchases |
| `prior_min_purchase_value` | numeric | minimum earlier purchase value | |
| `prior_max_purchase_value` | numeric | maximum earlier purchase value | |
| `prior_mean_gap_days` | numeric | mean gap between earlier purchases (days) | negative values present |
| `prior_std_gap_days` | numeric | std of gaps between earlier purchases | missing when fewer than 3 prior purchases (structural) |

### Rolling activity (previous 30 / 90 / 180 / 365 days)

| column | type | description | notable values |
|--------|------|-------------|----------------|
| `purchase_count_30d`, `_90d`, `_180d`, `_365d` | numeric | number of purchases in the window before the current one | max 11 / 22 / 37 / 60 |
| `spend_30d`, `_90d`, `_180d`, `_365d` | numeric (EUR) | customer spend in the window before the current one | `spend_365d` has sentinel and negative values |

### Other

| column | type | description | notable values |
|--------|------|-------------|----------------|
| `random_noise` | numeric | additional numerical field; **assess whether it carries information** | roughly standard-normal; correlation with `repeat_purchase_90d` is about -0.01 |

### `clientes.csv` (customer-level, join on `customer_id`)

| column | type | description | notable values |
|--------|------|-------------|----------------|
| `customer_id` | identifier | join key | unique in this file |
| `country_or_region` | categorical | country | 11 levels, `CT10` ~94% |
| `commercial_region` | categorical | commercial region | 37 levels, 114 missing |
| `island` | categorical | island | 10 levels, 578 missing |
| `municipality` | categorical | municipality | 159 missing |
| `city` | categorical | city | 546 missing |
| `postal_area` | categorical | postal area | 71 missing |
| `postal_code` | categorical | postal code | 170 missing |
| `street` | categorical | street | 598 missing |
| `address` | categorical | address | 6 missing |
| `customer_type` | numeric | customer type | **entirely empty** (1,143 of 1,143 missing) |
| `company_name` | categorical | anonymised company name | |
| `customer_since_year` | numeric | year the customer relationship started | 2015 to 2026, median 2015 |

### `sample_submission.csv`

| column | type | description |
|--------|------|-------------|
| `ID` | identifier | row id from `test.csv` |
| `repeat_purchase_90d` | binary | predicted class (0/1); the file contains a simple baseline |
## DEPOIS APAGARRRRRRRRRRRRRRRRRRRRRRRRRRRRR
## Known data issues (from initial profiling)

These are observations from a first pass and should be verified and documented
in your own cleaning step.

- **Empty rows in train.** 65 rows have every purchase and history field
  missing (monetary totals, counts, dates, categoricals, `random_noise`), yet
  still carry `customer_id`, `ID` and a target. These carry no predictive
  information. Test has no such block (its maximum missing count per column is 76,
  all in structurally empty history fields).
- **Sentinel values.** `prior_mean_purchase_value` and `spend_365d` contain
  values of 1,000,000,000 (16 and 15 rows in train, 2 and 2 in test).
- **Impossible negatives.** Negative `days_since_previous_purchase`,
  `prior_mean_gap_days`, `prior_mean_purchase_value` and `spend_365d`
  (16, 16, 16 and 15 rows in train; 2 each in test). These appear to coincide
  with the sentinel rows and are worth checking together.
- **Heavy tails.** Purchase values, spend and counts are highly right-skewed
  (e.g. `Total a Pagar` up to ~22k, `spend_next_90d` up to ~25.6k with median
  ~986).
- **Missing categoricals.** `payment_type`, `salesperson`, `transport_method`,
  `warehouse` and `spend_365d` have about 260 missing values in train beyond
  the 65 empty rows, and 30 in test.
- **Structural missingness.** Recency, gap and std-of-history features are
  missing by construction for customers with few prior purchases. Missingness
  itself is informative, so consider flags.
- **Rare and unseen levels.** Several categorical levels appear once (e.g.
  zones 6 and 7), and `transport_method` has 80 levels. Plan for unseen
  categories at prediction time.
- **`spend_next_90d` is empty for non-returners**, not zero. It is also empty
  for 229 returning rows, which need to be understood before training the
  regressor. All 65 empty rows lack the target as well.
- **Hierarchical geography in `clientes.csv`** is partly missing and very
  high-cardinality at the fine levels (city, street, address). Customer type is
  unusable.
- **Customer overlap.** Many customers appear in both train and test, so
  customer-level features (history, `clientes.csv`) are legitimate but
  validation should avoid leaking a customer's future into its past.

## Rules to keep in mind

- Features must be computable at the time of purchase.
- Each test row must be predicted using only that row, the training data and
  `clientes.csv` (never other test rows).
- `spend_next_90d` must never be used as a classification feature.

Source: provided by the course (Nova IMS, ETAI 2026/27 group project brief).