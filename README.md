
# ETAI Project 2026/27 - Everything & Then Some

**Group 23: Exploratory Topics of Artificial Intelligence**

- Ariana Louro nº 20231683
- Marta Romão nº 20231834
- Matheus Burani nº 20231600/20260577


Git repo https://github.com/martaclromao2005-del/ETAI_Project26-27.git

## Project Overview

This project predicts customer purchasing behavior over the next 90 days through two machine learning tasks:

- **Classification:** Predict whether a customer will make another purchase (`repeat_purchase_90d`).
- **Regression:** Predict how much a customer will spend if they return (`spend_next_90d`).

The final models are Oblique Random Forest for classification and XGBoost with RFE feature selection for regression.

Detailed methodology, model comparisons, and decisions are documented in `Notebooks/DECISIONS.md`.

## 1. Installation

**Python 3.14 is required.** The dependencies were tested with Python 3.14.7 on Windows.

### Windows (PowerShell)

```powershell
py -3.14 -m venv ETAIvenv314
.\ETAIvenv314\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3.14 -m venv ETAIvenv314
source ETAIvenv314/bin/activate
python -m pip install -r requirements.txt
```

The environment only needs to be created once. For future sessions, activate it using the corresponding command above.

**VS Code:** Select the `ETAIvenv314` interpreter using `Ctrl + Shift + P` → `Python: Select Interpreter`.

## 2. Run the Project

Make sure the virtual environment is activated before running the project.

To execute the complete pipeline:

```bash
python main.py
```

This performs preprocessing, feature selection, cross-validation, hyperparameter tuning, model evaluation, and final training.

It also saves the trained models, generates Kaggle predictions, and runs explainability analyses when enabled in `config.yaml`.

The Open-Ended Analysis runs automatically at the end of the complete pipeline.

To run only one task:

```bash
python main.py --task classification
python main.py --task regression
```

## 3. Generate Predictions

After training, the models are saved in `models/`.

To generate Kaggle predictions without retraining:

```bash
python predict.py batch Project_data/test.csv results/submission.csv
```

This generates:

- `results/submission.csv` — Kaggle submission.
- `results/submission_spend.csv` — spending predictions.
- `results/submission_full.csv` — detailed predictions.


To predict a single purchase using the provided examples:

**New customer:**
```bash
python predict.py single examples/new_customer.json
```

**Returning customer:**
```bash
python predict.py single examples/returning_customer.json
```

To predict a different purchase, provide a JSON file with the same structure as the examples.

## 4. Validate the Pipeline

After training, run the leakage checks:

```bash
python check_leakage.py
```

The script verifies the chronological splits, feature safety, and independence of test predictions.

## 5. Project Files

## 5. Project Structure

```
.
├── main.py                  # entry point: train, evaluate, save the models and generate predictions
├── predict.py               # entry point: batch or single predictions with the saved models
├── app.py                   # Streamlit app: insights and presentation for the company
├── check_leakage.py         # data leakage checks
├── config.yaml              # pipeline and model settings
├── requirements.txt         # pinned Python dependencies
├── .gitignore
├── src/
│   ├── data.py              # data loading
│   ├── preprocessing.py     # data cleaning and preprocessing
│   ├── model.py             # model construction 
│   ├── tuning.py            # hyperparameter tuning
│   ├── evaluate.py          # cross-validation and model evaluation
│   ├── explanation.py       # model explainability 
│   ├── open_ended.py        # Open-Ended Analysis
│   └── results.py           # saves run reports and results
├── Notebooks/
│   ├── EDA.ipynb                      # exploratory data analysis
│   ├── Feature_Engineering.ipynb      # feature engineering
│   ├── feature_selection.ipynb        # feature selection
│   └── DECISIONS.md                   # methodology, model comparisons and decisions
├── Project_data/
│   ├── train.csv                # training data
│   ├── test.csv                 # test data for predictions
│   ├── clientes.csv             # customer data
│   ├── sample_submission.csv    # Kaggle submission format
│   └── README.md                # data description
├── examples/
│   ├── new_customer.json        # example input: new customer
│   └── returning_customer.json  # example input: returning customer
├── models/                  # created automatically 
└── results/                 # created automatically

```


## 6. Reproducibility

The project uses fixed random seeds, chronological validation, and pinned library versions.

For a fresh installation, run:

```bash
python main.py
python check_leakage.py
```

The full methodology and experimental results are available in `Notebooks/DECISIONS.md`.

## 7. App

Client interface and presentation to the company with meaningfull insights.

```bash
streamlit run app.py
```
App link :

Disclaimer: this app was built with help from AI tools. All forecasts, insights, and suggestions are based on historical data and may not always be accurate. Please use them as a guide to support your decisions, not as a replacement for human judgment.