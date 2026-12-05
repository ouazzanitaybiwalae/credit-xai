"""API FastAPI : /predict (prédiction + top-3 SHAP) et /explain-text (GenAI).

USE_REGISTRY=1 : charge modèle + encodeur + explainer depuis le MLflow Model Registry
(alias "champion"). Sinon : dossier local artifacts/ (Docker, développement).
"""
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.genai import explain_text

app = FastAPI(title="Credit risk XAI")
PRED_LOG = Path(os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl"))


def load_bundle():
    if os.environ.get("USE_REGISTRY") == "1":
        import mlflow
        import mlflow.xgboost

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mv = mlflow.MlflowClient().get_model_version_by_alias(
            "credit-risk", os.environ.get("MODEL_ALIAS", "champion"))
        model = mlflow.xgboost.load_model(f"models:/credit-risk/{mv.version}")
        get = lambda n: joblib.load(  # noqa: E731
            mlflow.artifacts.download_artifacts(f"runs:/{mv.run_id}/bundle/{n}"))
        return model, get("encoder.joblib"), get("explainer.joblib"), f"registry:v{mv.version}"
    model = xgb.XGBClassifier()
    model.load_model("artifacts/model.json")
    return (model, joblib.load("artifacts/encoder.joblib"),
            joblib.load("artifacts/explainer.joblib"), "local")


model, enc, explainer, SOURCE = load_bundle()
EXPECTED = list(enc.feature_names_in_)
CATS = dict(zip(enc.transformers_[0][2], enc.named_transformers_["cat"].categories_))


class Applicant(BaseModel):
    features: dict  # {"duration": 24, "credit_amount": 3000, "checking_status": "<0", ...}


def compute(features: dict):
    missing = [c for c in EXPECTED if c not in features]
    if missing:
        raise HTTPException(422, f"Variables manquantes : {missing}")
    unknown = {c: features[c] for c in CATS if features[c] not in CATS[c]}
    if unknown:
        raise HTTPException(422, f"Modalités inconnues : {unknown}")
    try:
        X = enc.transform(pd.DataFrame([features])[EXPECTED])
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Variables invalides : {e}")
    proba = float(model.predict_proba(X)[0, 1])
    sv = explainer.shap_values(X)[0]
    top = np.argsort(-np.abs(sv))[:3]
    factors = [
        {
            "feature": str(X.columns[i]),
            "value": features.get(str(X.columns[i])),  # valeur d'origine, lisible
            "encoded_value": float(X.iloc[0, i]),  # valeur vue par le modèle
            "shap": float(sv[i]),
            "effect": "augmente le risque" if sv[i] > 0 else "réduit le risque",
        }
        for i in top
    ]
    # Journal des explications en production : sert au monitoring (--from-logs)
    PRED_LOG.parent.mkdir(parents=True, exist_ok=True)
    with PRED_LOG.open("a") as f:
        f.write(json.dumps({"ts": time.time(), "x": X.iloc[0].tolist(),
                            "shap": [float(v) for v in sv]}) + "\n")
    return proba, "défaut" if proba > 0.5 else "pas de défaut", factors


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {"source": SOURCE, "n_features": len(EXPECTED)}


@app.post("/predict")
def predict(a: Applicant):
    proba, label, factors = compute(a.features)
    return {"default_probability": proba, "prediction": label, "top_factors": factors}


@app.post("/explain-text")
def explain(a: Applicant):
    """Explication en langage naturel (LLM si ANTHROPIC_API_KEY est définie)."""
    proba, label, factors = compute(a.features)
    text, source = explain_text(proba, label, factors)
    return {
        "default_probability": proba,
        "prediction": label,
        "top_factors": factors,
        "explanation": text,
        "explanation_source": source,
    }