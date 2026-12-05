import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


def load():
    ex = joblib.load("artifacts/explainer.joblib")
    X = pd.read_csv("artifacts/X_ref.csv")
    m = xgb.XGBClassifier()
    m.load_model("artifacts/model.json")
    return ex, X, m


def test_loaded_explainer_matches_saved_shap():
    ex, X, _ = load()
    np.testing.assert_allclose(ex.shap_values(X),
                               np.load("artifacts/shap_ref.npy"), atol=1e-5)


def test_additivity():
    ex, X, m = load()
    sv = ex.shap_values(X)
    margin = m.predict(X, output_margin=True)
    np.testing.assert_allclose(sv.sum(1) + ex.expected_value, margin, atol=1e-3)


def test_top_features_ranking_stable():
    ex, X, _ = load()
    sv = ex.shap_values(X)
    now = pd.Series(np.abs(sv).mean(0), index=X.columns).nlargest(5).index
    ref = json.load(open("artifacts/top_features.json"))[:5]
    assert len(set(now) & set(ref)) >= 4
