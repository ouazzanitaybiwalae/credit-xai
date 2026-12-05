import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from monitoring.fairness_report import compute_fairness


def test_fairness_table_is_consistent():
    enc = joblib.load("artifacts/encoder.joblib")
    X = pd.read_csv("artifacts/X_ref.csv")
    sv = np.load("artifacts/shap_ref.npy")
    m = xgb.XGBClassifier()
    m.load_model("artifacts/model.json")
    df = compute_fairness(m, enc, X, sv)
    assert {"age", "foreign_worker", "personal_status"} == set(df["variable"])
    for var, block in df.groupby("variable"):
        assert block["n"].sum() == len(X)  # chaque client dans exactement un groupe
        assert block["ratio_acceptation"].max() == 1.0
        assert (block["ratio_acceptation"] <= 1.0).all()