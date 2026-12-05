"""Le modèle ET l'explainer versionnés dans MLflow sont rechargeables et cohérents."""
import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

mlflow.set_tracking_uri("sqlite:///mlflow.db")
CLIENT = mlflow.MlflowClient()


@pytest.fixture(scope="module")
def mv():
    return CLIENT.get_model_version_by_alias("credit-risk", "champion")


def test_registry_has_champion_alias(mv):
    assert mv.run_id


def test_registry_model_equals_local_model(mv):
    X = pd.read_csv("artifacts/X_ref.csv").head(50)
    reg = mlflow.xgboost.load_model(f"models:/credit-risk/{mv.version}")
    local = xgb.XGBClassifier()
    local.load_model("artifacts/model.json")
    np.testing.assert_allclose(reg.predict_proba(X), local.predict_proba(X), atol=1e-6)


def test_explainer_reloaded_from_mlflow_matches_saved_shap(mv):
    p = mlflow.artifacts.download_artifacts(f"runs:/{mv.run_id}/bundle/explainer.joblib")
    ex = joblib.load(p)
    X = pd.read_csv("artifacts/X_ref.csv")
    np.testing.assert_allclose(ex.shap_values(X), np.load("artifacts/shap_ref.npy"), atol=1e-5)


def test_mlflow_shap_flavor_logged(mv):
    paths = [a.path for a in CLIENT.list_artifacts(mv.run_id, "explainer")]
    assert any(p.endswith("MLmodel") for p in paths)