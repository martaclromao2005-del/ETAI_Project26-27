
# ETAI Project 2026/27 - Everything & Then Some

**Group 23: Exploratory Topics of Artificial Intelligence**

- Ariana Louro nº 20231683
- Marta Romão nº 20231834
- Matheus Burani nº 20231600/20260577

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

## 2. Run the Project

To execute the complete pipeline:

```bash
python main.py
```

This performs preprocessing, feature selection, cross-validation, hyperparameter tuning, model evaluation, and final training.

It also saves the trained models, generates Kaggle predictions, and runs explainability analyses when enabled in `config.yaml`.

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

To predict one individual purchase:

```bash
python predict.py single new_purchase.json
```

A JSON file containing the required purchase information must be provided.

## 4. Validate the Pipeline

After training, run the leakage checks:

```bash
python check_leakage.py
```

The script verifies the chronological splits, feature safety, and independence of test predictions.

## 5. Project Files

| File / Folder | Description |
|---|---|
| `main.py` | Complete training and evaluation pipeline |
| `predict.py` | Batch and individual predictions |
| `check_leakage.py` | Data leakage validation |
| `config.yaml` | Pipeline and model configuration |
| `requirements.txt` | Python dependencies |
| `src/` | Preprocessing, modeling, evaluation, and explainability code |
| `Notebooks/` | EDA, feature engineering, feature selection, and decisions |
| `Project_data/` | Input datasets |
| `models/` | Saved trained models |
| `results/` | Reports, predictions, and visualizations |

**Note:** The `models/` and `results/` directories are excluded from Git. They are generated locally when running the pipeline.

## 6. Reproducibility

The project uses fixed random seeds, chronological validation, and pinned library versions.

For a fresh installation, run:

```bash
python main.py
python check_leakage.py
```

The full methodology and experimental results are available in `Notebooks/DECISIONS.md`.
