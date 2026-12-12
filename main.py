"""CodeAlpha Task 1 - Credit Scoring Model. Run: python main.py"""
import argparse

import pandas as pd

from src.data_generator import generate_credit_data
from src.predict import score_applicants
from src.train import run_training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="Path to a real CSV with a 'creditworthy' column (1/0)")
    ap.add_argument("--samples", type=int, default=5000)
    args = ap.parse_args()

    if args.data:
        df = pd.read_csv(args.data)
    else:
        df = generate_credit_data(args.samples)
        df.to_csv("data/credit_data.csv", index=False)
        print("Synthetic dataset saved to data/credit_data.csv")

    best, summary, model = run_training(df, out_dir=".")
    print("\nModel comparison:\n", summary)
    print(f"\nBest model (by ROC-AUC): {best}")

    sample = df.drop(columns=["creditworthy"]).head(5)
    print("\nSample predictions:\n", score_applicants(model, sample)[
        ["income", "late_payments", "credit_probability", "credit_score", "decision"]])


if __name__ == "__main__":
    main()
