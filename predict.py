"""Score a single customer with the trained churn model.

    python predict.py                      # built-in sample customer
    python predict.py --tenure 4 --contract "Month-to-month" --tickets 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).parent

SAMPLE = {
    "tenure_months": 4,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check",
    "monthly_charges": 95.50,
    "total_charges": 382.00,
    "num_support_tickets": 5,
    "late_payments": 2,
    "data_usage_gb": 210.0,
    "streaming_subscriptions": 2,
    "age": 41,
    "senior_citizen": 0,
}


def predict(customer: dict) -> float:
    """Return the churn probability for one customer dict."""
    model = joblib.load(ROOT / "artifacts" / "model.pkl")
    return float(model.predict_proba(pd.DataFrame([customer]))[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenure", type=int, default=SAMPLE["tenure_months"])
    parser.add_argument("--contract", default=SAMPLE["contract_type"])
    parser.add_argument("--tickets", type=int, default=SAMPLE["num_support_tickets"])
    args = parser.parse_args()
    customer = dict(SAMPLE, tenure_months=args.tenure,
                    contract_type=args.contract, num_support_tickets=args.tickets)
    proba = predict(customer)
    risk = "HIGH" if proba >= 0.6 else "MEDIUM" if proba >= 0.35 else "LOW"
    print(f"Customer: tenure={customer['tenure_months']}mo, contract={customer['contract_type']}, "
          f"tickets={customer['num_support_tickets']}, monthly=${customer['monthly_charges']}")
    print(f"Churn probability: {proba:.1%}  ->  risk band: {risk}")


if __name__ == "__main__":
    main()
