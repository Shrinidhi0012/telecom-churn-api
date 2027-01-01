import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.api import app
from churn.data import CATEGORIES, EXAMPLE, FEATURES, load
from churn.model import candidates, make_pipeline


def synthetic(n=200):
    """Offline stand-in for the real data, so tests need no network."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({name: rng.choice(v, n) for name, v in CATEGORIES.items()})
    X["SeniorCitizen"] = rng.integers(0, 2, n)
    X["tenure"] = rng.integers(0, 72, n)
    X["MonthlyCharges"] = rng.uniform(18, 118, n)
    X["TotalCharges"] = X["tenure"] * X["MonthlyCharges"]
    y = ((X["Contract"] == "Month-to-month") & (rng.random(n) < 0.7)).astype(int)
    return X[FEATURES], y


@pytest.mark.parametrize("name", list(candidates()))
def test_predict_with_explanation(name, tmp_path, monkeypatch):
    X, y = synthetic()
    pipeline = make_pipeline(candidates()[name]).fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": pipeline, "model_name": name,
                 "background": pipeline.named_steps["prep"].transform(X)}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as client:
        response = client.post("/predict?top_n=3", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert len(body["top_factors"]) == 3


def test_missing_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "none.joblib"))
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/predict", json=EXAMPLE).status_code == 503


def test_rejects_invalid_input():
    with TestClient(app) as client:
        bad = {**EXAMPLE, "Contract": "Weekly"}
        assert client.post("/predict", json=bad).status_code == 422


def test_blank_total_charges_becomes_zero(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame([{**EXAMPLE, "TotalCharges": " ", "Churn": "No"}]).to_csv(path, index=False)
    X, y = load(path)
    assert X["TotalCharges"].iloc[0] == 0
    assert y.iloc[0] == 0
