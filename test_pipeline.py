import numpy as np
import pandas as pd
import pytest

from src.data_generator import TARGET, generate_credit_data
from src.features import add_features
from src.predict import load_model, score_applicants
from src.train import run_training


@pytest.fixture(scope="module")
def df():
    return generate_credit_data(1500, seed=0)


def test_data_shape_and_target(df):
    assert len(df) == 1500
    assert set(df[TARGET].unique()) == {0, 1}
    assert 0.2 < df[TARGET].mean() < 0.95  # not degenerate


def test_data_is_reproducible():
    a, b = generate_credit_data(200, seed=1), generate_credit_data(200, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_feature_engineering(df):
    out = add_features(df)
    for c in ["debt_to_income", "loan_to_income", "has_late_payment", "log_income"]:
        assert c in out.columns
    assert not np.isinf(out.select_dtypes("number").to_numpy(dtype=float)).any()
    assert "debt_to_income" not in df.columns  # original untouched


def test_zero_income_does_not_crash():
    d = generate_credit_data(50, seed=3)
    d.loc[0, "income"] = 0
    assert np.isnan(add_features(d).loc[0, "debt_to_income"])


def test_training_and_metrics(df, tmp_path):
    best, summary, model = run_training(df, out_dir=str(tmp_path))
    assert best in summary.index
    assert summary.loc[best, "roc_auc"] > 0.7
    assert (summary.values >= 0).all() and (summary.values <= 1).all()
    for f in ["models/credit_model.joblib", "reports/roc_curves.png",
              "reports/confusion_matrix.png", "reports/metrics.json"]:
        assert (tmp_path / f).exists()


def test_prediction_output(df, tmp_path):
    run_training(df, out_dir=str(tmp_path))
    model = load_model(str(tmp_path / "models" / "credit_model.joblib"))
    res = score_applicants(model, df.drop(columns=[TARGET]).head(10))
    assert res["credit_probability"].between(0, 1).all()
    assert res["credit_score"].between(300, 850).all()
    assert set(res["decision"]) <= {"APPROVE", "REJECT"}


def test_risky_applicant_scores_lower_than_safe(df, tmp_path):
    run_training(df, out_dir=str(tmp_path))
    model = load_model(str(tmp_path / "models" / "credit_model.joblib"))
    base = dict(age=40, employment_years=10, num_credit_cards=3, credit_history_years=15,
                home_ownership="OWN", loan_purpose="home")
    safe = pd.DataFrame([{**base, "income": 120000, "total_debt": 5000, "late_payments": 0,
                          "credit_utilization": 0.1, "loan_amount": 15000}])
    risky = pd.DataFrame([{**base, "income": 20000, "total_debt": 30000, "late_payments": 8,
                           "credit_utilization": 0.95, "loan_amount": 22000}])
    p_safe = score_applicants(model, safe)["credit_probability"][0]
    p_risky = score_applicants(model, risky)["credit_probability"][0]
    assert p_safe > p_risky
