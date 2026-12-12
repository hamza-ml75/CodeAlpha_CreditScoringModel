"""Feature engineering and preprocessing."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["home_ownership", "loan_purpose"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create financial-history features. Returns a new DataFrame."""
    df = df.copy()
    income = df["income"].replace(0, np.nan)
    df["debt_to_income"] = df["total_debt"] / income
    df["loan_to_income"] = df["loan_amount"] / income
    df["debt_per_card"] = df["total_debt"] / (df["num_credit_cards"] + 1)
    df["late_per_history_year"] = df["late_payments"] / (df["credit_history_years"] + 1)
    df["has_late_payment"] = (df["late_payments"] > 0).astype(int)
    df["log_income"] = np.log1p(df["income"])
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in CATEGORICAL if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)])
