"""Load the trained model and score new applicants."""
import joblib
import pandas as pd

from src.features import add_features


def load_model(path: str = "models/credit_model.joblib"):
    return joblib.load(path)


def score_applicants(model, applicants: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Return probability of creditworthiness, a 300-850 style score and a decision."""
    X = add_features(applicants)
    prob = model.predict_proba(X)[:, 1]
    out = applicants.copy()
    out["credit_probability"] = prob.round(4)
    out["credit_score"] = (300 + prob * 550).round().astype(int)
    out["decision"] = ["APPROVE" if p >= threshold else "REJECT" for p in prob]
    return out
