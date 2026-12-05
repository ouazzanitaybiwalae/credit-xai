import json

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import app

sv = np.load("artifacts/shap_ref.npy")
X = pd.read_csv("artifacts/X_ref.csv")
imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
print(imp.head(5).round(3).to_string())

ex = {
    "checking_status": "<0", "duration": 36,
    "credit_history": "critical/other existing credit", "purpose": "new car",
    "credit_amount": 9000, "savings_status": "<100", "employment": "<1",
    "installment_commitment": 4, "personal_status": "male single",
    "other_parties": "none", "residence_since": 2,
    "property_magnitude": "no known property", "age": 24,
    "other_payment_plans": "none", "housing": "rent", "existing_credits": 1,
    "job": "skilled", "num_dependents": 1, "own_telephone": "none",
    "foreign_worker": "yes",
}
r = TestClient(app).post("/predict", json={"features": ex}).json()
print(json.dumps(r, indent=2, ensure_ascii=False))