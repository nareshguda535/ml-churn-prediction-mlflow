"""Synthetic telecom churn dataset, generated in-code (no external data).

Churn is driven by a known risk function — month-to-month contracts, fiber
pricing, support tickets, late payments and short tenure all raise churn
probability — plus noise, so models have real signal to learn but cannot
memorise a deterministic rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["Fiber optic", "DSL", "None"]
PAYMENTS = ["Electronic check", "Credit card", "Bank transfer", "Mailed check"]


def make_customers(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate ``n`` synthetic customers with a binary ``churn`` label."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, size=n)
    contract = rng.choice(CONTRACTS, size=n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(INTERNET, size=n, p=[0.45, 0.35, 0.20])
    monthly = (
        20
        + (internet == "Fiber optic") * rng.uniform(35, 60, n)
        + (internet == "DSL") * rng.uniform(15, 35, n)
        + rng.uniform(0, 25, n)
    ).round(2)
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(n)],
            "tenure_months": tenure,
            "contract_type": contract,
            "internet_service": internet,
            "payment_method": rng.choice(PAYMENTS, size=n),
            "monthly_charges": monthly,
            "total_charges": (monthly * tenure * rng.uniform(0.9, 1.1, n)).round(2),
            "num_support_tickets": rng.poisson(1.2, size=n),
            "late_payments": rng.poisson(0.6, size=n),
            "data_usage_gb": np.where(
                internet == "None", 0, rng.gamma(2.0, 40.0, size=n)
            ).round(1),
            "streaming_subscriptions": rng.integers(0, 4, size=n),
            "age": rng.integers(18, 80, size=n),
            "senior_citizen": rng.integers(0, 2, size=n),
        }
    )
    # Known risk function (log-odds) + noise.
    logit = (
        -1.6
        + 1.5 * (df["contract_type"] == "Month-to-month")
        - 0.9 * (df["contract_type"] == "Two year")
        + 0.55 * (df["internet_service"] == "Fiber optic")
        + 0.28 * df["num_support_tickets"]
        + 0.35 * df["late_payments"]
        - 0.035 * df["tenure_months"]
        + 0.012 * df["monthly_charges"]
        + rng.normal(0, 0.5, size=n)
    )
    df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


if __name__ == "__main__":
    data = make_customers()
    print(data.head())
    print(f"\n{len(data)} customers, churn rate: {data['churn'].mean():.1%}")
