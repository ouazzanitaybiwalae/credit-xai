"""API FastAPI : /predict (prédiction + top-3 SHAP) et /explain-text (GenAI)."""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.genai import explain_text

app = FastAPI(title="Credit risk XAI")

enc = joblib.load("artifacts/encoder.joblib")
explainer = joblib.load("artifacts/explainer.joblib")
model = xgb.XGBClassifier()
model.load_model("artifacts/model.json")


class Applicant(BaseModel):
    features: dict  # {"duration": 24, "credit_amount": 3000, "checking_status": "<0", ...}


def compute(features: dict):
    try:
        X = enc.transform(pd.DataFrame([features]))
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
    return proba, "défaut" if proba > 0.5 else "pas de défaut", factors


@app.get("/health")
def health():
    return {"status": "ok"}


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
