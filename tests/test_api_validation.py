import pandas as pd
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def row():
    X = pd.read_csv("data/credit-g.csv").drop(columns="class")
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in X.iloc[0].to_dict().items()}


def test_unknown_category_rejected():
    r = row()
    r["checking_status"] = "INCONNU"
    assert client.post("/predict", json={"features": r}).status_code == 422


def test_missing_feature_rejected():
    r = row()
    r.pop("duration")
    assert client.post("/predict", json={"features": r}).status_code == 422


def test_model_info():
    assert client.get("/model-info").json()["n_features"] == 20