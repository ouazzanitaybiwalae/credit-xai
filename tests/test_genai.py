import pandas as pd
from fastapi.testclient import TestClient

from app import app
from src.genai import build_prompt, explain_text, template_explanation

FACTORS = [
    {"feature": "duration", "value": 36, "effect": "augmente le risque", "shap": 0.62},
    {"feature": "credit_amount", "value": 9000, "effect": "augmente le risque", "shap": 0.64},
    {"feature": "age", "value": 24, "effect": "réduit le risque", "shap": -0.1},
]


def test_prompt_contains_only_given_facts():
    p = build_prompt(0.9, "défaut", FACTORS)
    assert "duration = 36" in p and "90%" in p


def test_template_mentions_all_factors():
    t = template_explanation(0.9, "défaut", FACTORS)
    assert all(f["feature"] in t for f in FACTORS)


def test_fallback_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    text, source = explain_text(0.9, "défaut", FACTORS)
    assert source == "template" and text


def test_explain_endpoint(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    row = pd.read_csv("data/credit-g.csv").drop(columns="class").iloc[0].to_dict()
    row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
    r = TestClient(app).post("/explain-text", json={"features": row})
    assert r.status_code == 200
    body = r.json()
    assert body["explanation"] and len(body["top_factors"]) == 3
