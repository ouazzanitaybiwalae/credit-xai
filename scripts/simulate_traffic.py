"""Envoie du trafic à l'API (en process) pour alimenter logs/predictions.jsonl.

python -m scripts.simulate_traffic --n 200            # trafic normal
python -m scripts.simulate_traffic --n 200 --drift    # population dérivée
"""
import argparse

import pandas as pd
from fastapi.testclient import TestClient

from app import app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()

    X = pd.read_csv("data/credit-g.csv").drop(columns="class")
    X = X.sample(args.n, replace=True, random_state=1).reset_index(drop=True)
    if args.drift:
        X["credit_amount"] = (X["credit_amount"] * 1.6).round().astype(int)
        X["duration"] = X["duration"] + 12
    client = TestClient(app)
    for _, row in X.iterrows():
        feats = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
        assert client.post("/predict", json={"features": feats}).status_code == 200
    print(f"{args.n} prédictions envoyées (drift={args.drift})")


if __name__ == "__main__":
    main()