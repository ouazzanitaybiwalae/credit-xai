import pandas as pd
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def sample():
    X = pd.read_csv("data/credit-g.csv").drop(columns="class")
    return {k: (v.item() if hasattr(v, "item") else v)
            for k, v in X.iloc[0].to_dict().items()}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_proba_and_3_factors():
    r = client.post("/predict", json={"features": sample()})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert len(body["top_factors"]) == 3
