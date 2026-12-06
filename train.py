"""Train and compare churn models with MLflow experiment tracking.

Models: Logistic Regression, Random Forest, and XGBoost (falls back to
sklearn Gradient Boosting when xgboost is not installed). Every run is logged
to a local MLflow SQLite store (./mlflow.db) with parameters, metrics and the
evaluation report; the best model by ROC-AUC is saved to artifacts/.

    python train.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_gen import make_customers

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
NUMERIC = [
    "tenure_months", "monthly_charges", "total_charges", "num_support_tickets",
    "late_payments", "data_usage_gb", "streaming_subscriptions", "age", "senior_citizen",
]
CATEGORICAL = ["contract_type", "internet_service", "payment_method"]
FEATURES = NUMERIC + CATEGORICAL


def build_preprocessor() -> ColumnTransformer:
    """Feature engineering: median-impute + scale numerics, one-hot categoricals."""
    numeric_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric_pipe, NUMERIC), ("cat", categorical_pipe, CATEGORICAL)]
    )


def candidate_models() -> dict[str, object]:
    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
        )
    except ImportError:
        print("xgboost not installed — using sklearn GradientBoosting as the third model")
        models["gradient_boosting"] = GradientBoostingClassifier(random_state=42)
    return models


def evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
    }


def main() -> None:
    df = make_customers()
    X = df[FEATURES]
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows | churn rate: {y.mean():.1%}")

    # MLflow 3.x: local SQLite backend (the old ./mlruns file store is blocked
    # by default in MLflow 3). Everything stays on this machine.
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("churn-prediction")

    results: dict[str, dict[str, float]] = {}
    best_name, best_auc, best_model = "", 0.0, None
    for name, model in candidate_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        results[name] = metrics
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, "features": len(FEATURES), "train_rows": len(X_train)})
            mlflow.log_metrics(metrics)
            mlflow.set_tag("dataset", "synthetic-telecom-v1")
        print(f"{name:22s} ROC-AUC {metrics['roc_auc']:.4f}  F1 {metrics['f1']:.4f}  "
              f"recall {metrics['recall']:.4f}")
        if metrics["roc_auc"] > best_auc:
            best_name, best_auc, best_model = name, metrics["roc_auc"], pipe

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    joblib.dump(best_model, artifacts / "model.pkl")
    (artifacts / "metrics.json").write_text(
        json.dumps({"best_model": best_name, "results": results}, indent=2)
    )

    report = ["# Churn model evaluation report", "",
              f"Dataset: synthetic telecom customers (n={len(df)}, churn rate {y.mean():.1%}). "
              f"Held-out test set: {len(X_test)} rows. Best model: **{best_name}** "
              f"(ROC-AUC {best_auc:.4f}).", "",
              "| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |",
              "|---|---|---|---|---|---|"]
    for name, m in sorted(results.items(), key=lambda kv: -kv[1]["roc_auc"]):
        report.append(
            f"| {name} | {m['roc_auc']:.4f} | {m['accuracy']:.4f} | {m['precision']:.4f} "
            f"| {m['recall']:.4f} | {m['f1']:.4f} |"
        )
    report += ["", "Full experiment history: run `mlflow ui --backend-store-uri sqlite:///mlflow.db` "
               "in this folder and open the local UI."]
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "evaluation_report.md").write_text("\n".join(report) + "\n")
    print(f"\nBest model: {best_name} (ROC-AUC {best_auc:.4f}) -> artifacts/model.pkl")
    print("Report written to reports/evaluation_report.md; runs logged to ./mlflow.db")


if __name__ == "__main__":
    main()
