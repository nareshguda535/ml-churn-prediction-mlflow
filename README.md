# Churn Prediction with MLflow — Classical ML End-to-End

An end-to-end churn-prediction project on a synthetic telecom dataset that is
generated in-code with a known risk function. Three model families are
trained, compared on a held-out test set, and tracked in MLflow; the best
model is saved for scoring.

## What it demonstrates

- Synthetic dataset design with realistic signal (contract type, tenure,
  support tickets, late payments drive churn) — no external data files
- Feature engineering with an sklearn `ColumnTransformer` (median imputation +
  scaling for numerics, one-hot encoding for categoricals) inside a single
  `Pipeline`, so preprocessing can never leak or drift between train/serve
- Model comparison: Logistic Regression vs Random Forest vs XGBoost
  (automatic fallback to Gradient Boosting if xgboost is unavailable)
- MLflow experiment tracking: parameters, metrics and tags per run in a local
  SQLite store (`mlflow.db`), plus a generated evaluation report
- A standalone prediction script that loads the saved best model

## Tech stack

Python · pandas · scikit-learn · XGBoost · MLflow · joblib

## Architecture

```mermaid
flowchart LR
    GEN[data_gen.py<br/>synthetic customers] --> SPLIT[train/test split<br/>stratified]
    SPLIT --> PIPE[Pipeline: ColumnTransformer<br/>+ model]
    PIPE --> EVAL[Evaluation<br/>ROC-AUC / F1 / recall]
    EVAL --> MLF[(MLflow<br/>./mlflow.db (SQLite))]
    EVAL --> REP[reports/<br/>evaluation_report.md]
    EVAL --> ART[artifacts/model.pkl]
    ART --> PRED[predict.py<br/>single-customer scoring]
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run the demo

```bash
python demo.py        # trains all models, writes the report, scores 2 customers
python train.py       # training only
python predict.py --tenure 4 --contract "Month-to-month" --tickets 5
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse experiments
```

## Project structure

```
data_gen.py   synthetic telecom dataset with a known churn risk function
train.py      training, MLflow tracking, evaluation report, best-model export
predict.py    single-customer scoring CLI
demo.py       end-to-end runner
```

## Skills demonstrated

Supervised classification · feature engineering pipelines · model selection
and evaluation (ROC-AUC, precision/recall trade-offs) · experiment tracking
with MLflow · model persistence and serving basics · reproducible synthetic
data generation
