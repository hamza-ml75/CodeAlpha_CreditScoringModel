"""Generate a realistic synthetic credit dataset.

Used when no real dataset is available. To use a real dataset (e.g. German Credit
from UCI or "Give Me Some Credit" from Kaggle), save it as CSV with a binary
target column named `creditworthy` (1 = good, 0 = bad) and pass --data to main.py.
"""
import numpy as np
import pandas as pd

TARGET = "creditworthy"


def generate_credit_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 70, n_samples)
    income = np.clip(rng.lognormal(10.8, 0.5, n_samples), 12000, 400000).round(2)
    employment_years = np.clip(age - 20 - rng.integers(0, 12, n_samples), 0, 45)
    total_debt = (income * rng.uniform(0.0, 1.5, n_samples)).round(2)
    num_credit_cards = rng.integers(0, 9, n_samples)
    credit_history_years = np.clip(age - 18 - rng.integers(0, 15, n_samples), 0, 40)
    late_payments = rng.poisson(1.2, n_samples)
    credit_utilization = np.clip(rng.beta(2, 3, n_samples), 0, 1).round(3)
    loan_amount = (income * rng.uniform(0.1, 1.2, n_samples)).round(2)
    home_ownership = rng.choice(["RENT", "OWN", "MORTGAGE"], n_samples, p=[0.4, 0.2, 0.4])
    loan_purpose = rng.choice(
        ["education", "home", "car", "business", "personal"], n_samples,
        p=[0.15, 0.25, 0.25, 0.1, 0.25],
    )

    df = pd.DataFrame({
        "age": age, "income": income, "employment_years": employment_years,
        "total_debt": total_debt, "num_credit_cards": num_credit_cards,
        "credit_history_years": credit_history_years, "late_payments": late_payments,
        "credit_utilization": credit_utilization, "loan_amount": loan_amount,
        "home_ownership": home_ownership, "loan_purpose": loan_purpose,
    })

    # Latent risk score -> probability of being creditworthy
    dti = total_debt / income
    score = (
        1.2
        + 0.9 * np.log(income / 50000)
        - 2.2 * dti
        - 0.55 * late_payments
        - 1.6 * credit_utilization
        + 0.05 * credit_history_years
        + 0.03 * employment_years
        - 0.8 * (loan_amount / income)
        + np.where(home_ownership == "OWN", 0.4, 0)
        + rng.normal(0, 0.6, n_samples)
    )
    prob = 1 / (1 + np.exp(-score))
    df[TARGET] = (rng.uniform(size=n_samples) < prob).astype(int)

    # Inject a little missing data (realistic) so preprocessing is exercised
    for col in ["income", "employment_years", "credit_utilization"]:
        mask = rng.uniform(size=n_samples) < 0.02
        df.loc[mask, col] = np.nan
    return df
