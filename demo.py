"""End-to-end demo: generate data, train + compare models with MLflow
tracking, write the evaluation report, then score two sample customers.

    python demo.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def main() -> None:
    print("=== Churn prediction demo ===")
    subprocess.run([sys.executable, "train.py"], check=True, cwd=ROOT)
    print("\n--- Scoring a high-risk sample customer ---")
    subprocess.run([sys.executable, "predict.py"], check=True, cwd=ROOT)
    print("\n--- Scoring a loyal, low-risk customer ---")
    subprocess.run(
        [sys.executable, "predict.py", "--tenure", "60", "--contract", "Two year", "--tickets", "0"],
        check=True, cwd=ROOT,
    )
    print("\nDemo complete: see reports/evaluation_report.md and artifacts/")


if __name__ == "__main__":
    main()
