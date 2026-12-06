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

## Files

| file | rows | columns | description |
|------|------|---------|-------------|
| `train.csv` | 6,534 | 40 | historical purchase occasions with both targets |
| `test.csv` | 986 | 38 | later purchase occasions, same predictors, no targets |
| `clientes.csv` | 1,143 | 13 | optional customer-level table, joined on `customer_id` |
| `sample_submission.csv` | 986 | 2 | required Kaggle submission format (`ID`, `repeat_purchase_90d`) |

## Data dictionary
All category descriptions reflect working assumptions synthesized from industry benchmarks and exploratory data analysis.


### Identifiers and targets

| column | type | description |
|--------|------|-------------|
| `ID` | identifier | unique modelling-row and Kaggle submission identifier | 
| `customer_id` | identifier | anonymised customer id; join key for `clientes.csv` |
| `repeat_purchase_90d` | binary | **classification target** -- 1 if the customer purchases again within 90 days, else 0 | 
| `spend_next_90d` | numeric (EUR) | **regression target** -- total paid in the customer's later purchases within 90 days after the current one |
| `purchase_date` | date | anonymised purchase date; temporal order and intervals are preserved | 

### Current purchase -- monetary values

| column | type | description |
|--------|------|-------------|
| `Total a Pagar` | numeric | total payable |
| `Total Bruto` | numeric | gross total | 
| `Total Liquido` | numeric | net total |
| `Total Imp_` | numeric | total tax | 
| `Total Portes` | numeric | total shipping |
| `Total Desc_ Global` | numeric | total global discount | 
| `Total Desc_ Linha` | numeric | total line-level discount | 
| `Custo` | numeric | cost of the goods | 

### Current purchase -- details

| column | type | description |
|--------|------|-------------|
| `N_ Detalhes` | numeric | number of detail lines in the purchase occasion | 
| `invoice_count_current_purchase` | numeric | number of invoices in the purchase occasion | 

### Current purchase -- categoricals

All category labels are anonymised.

| column | type | description |
|--------|------|-------------|
| `payment_type` | categorical | payment terms | 
| `salesperson` | categorical | salesperson |
| `commercial_zone` | categorical | commercial zone |
| `transport_method` | categorical | transport / delivery method |
| `warehouse` | categorical | warehouse |
| `document_series` | categorical | document series |

### Customer history -- computed at purchase time

All 0 if first time client

| column | type | description |
|--------|------|-------------|
| `days_since_previous_purchase` | numeric | recency: days since the customer's previous purchase | 
| `customer_tenure_days` | numeric | days since the customer's first purchase |
| `prior_purchase_count` | numeric | number of earlier purchases |
| `prior_total_spend` | numeric | cumulative earlier spend |
| `prior_mean_purchase_value` | numeric | mean value of earlier purchases | 
| `prior_std_purchase_value` | numeric | std of earlier purchase values |
| `prior_min_purchase_value` | numeric | minimum earlier purchase value |
| `prior_max_purchase_value` | numeric | maximum earlier purchase value |
| `prior_mean_gap_days` | numeric | mean gap between earlier purchases (days) | 
| `prior_std_gap_days` | numeric | std of gaps between earlier purchases |

### Rolling activity (previous 30 / 90 / 180 / 365 days)

| column | type | description |
|--------|------|-------------|
| `purchase_count_30d`, `_90d`, `_180d`, `_365d` | numeric | number of purchases in the window before the current one |
| `spend_30d`, `_90d`, `_180d`, `_365d` | numeric (EUR) | customer spend in the window before the current one |

### Other

| column | type | description |
|--------|------|-------------|----------------|
| `random_noise` | numeric | additional numerical field | 

### `clientes.csv` -- customer-level

| column | type | description |
|--------|------|-------------|
| `customer_id` | identifier | join key | 
| `country_or_region` | categorical | country |
| `commercial_region` | categorical | commercial region | 
| `island` | categorical | island |
| `municipality` | categorical | municipality | 
| `city` | categorical | city |
| `postal_area` | categorical | postal area |
| `postal_code` | categorical | postal code | 
| `street` | categorical | street |
| `address` | categorical | address | 
| `customer_type` | numeric | customer type |
| `company_name` | categorical | anonymised company name |
| `customer_since_year` | numeric | year the customer relationship started | 

### `sample_submission.csv`

| column | type | description |
|--------|------|-------------|
| `ID` | identifier | row id from `test.csv` |
| `repeat_purchase_90d` | binary | predicted class (0/1); the file contains a simple baseline |

