"""Bonus : audit d'équité sur les variables sensibles (age, foreign_worker, personal_status).

Pour chaque groupe : probabilité moyenne de défaut, part des clients refusés,
SHAP moyen de la variable sensible, et ratio de parité (règle des 4/5 sur les acceptations).
Sans étiquettes sur le jeu de référence, on mesure le comportement du modèle,
pas son exactitude par groupe : un écart n'est pas une preuve de discrimination.

Usage : python -m monitoring.fairness_report
"""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

SEUIL = 0.8  # règle des 4/5


def decode(enc, X_ref: pd.DataFrame, col: str) -> pd.Series:
    cats = dict(zip(enc.transformers_[0][2], enc.named_transformers_["cat"].categories_))
    return X_ref[col].astype(int).map(lambda i: cats[col][i])


def groups(enc, X_ref: pd.DataFrame) -> dict:
    return {
        "age": np.where(X_ref["age"] < 25, "< 25 ans", ">= 25 ans"),
        "foreign_worker": decode(enc, X_ref, "foreign_worker").to_numpy(),
        "personal_status": decode(enc, X_ref, "personal_status").to_numpy(),
    }


def compute_fairness(model, enc, X_ref: pd.DataFrame, sv_ref: np.ndarray) -> pd.DataFrame:
    proba = model.predict_proba(X_ref)[:, 1]
    refused = proba > 0.5
    rows = []
    for feat, labels in groups(enc, X_ref).items():
        j = list(X_ref.columns).index(feat)
        block = []
        for g in sorted(set(labels)):
            m = labels == g
            block.append({
                "variable": feat, "groupe": g, "n": int(m.sum()),
                "proba_defaut_moy": float(proba[m].mean()),
                "part_refuses": float(refused[m].mean()),
                "shap_moyen": float(sv_ref[m, j].mean()),
            })
        best = max(1 - b["part_refuses"] for b in block)  # meilleur taux d'acceptation
        for b in block:
            b["ratio_acceptation"] = (1 - b["part_refuses"]) / best if best > 0 else 1.0
            flagged = b["ratio_acceptation"] < SEUIL and b["n"] >= 20
            b["statut"] = "à examiner" if flagged else "ok"
        rows.extend(block)
    return pd.DataFrame(rows)


def main():
    enc = joblib.load("artifacts/encoder.joblib")
    X_ref = pd.read_csv("artifacts/X_ref.csv")
    sv_ref = np.load("artifacts/shap_ref.npy")
    model = xgb.XGBClassifier()
    model.load_model("artifacts/model.json")
    df = compute_fairness(model, enc, X_ref, sv_ref)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    df.to_csv("monitoring/fairness_table.csv", index=False)
    print("\nTable : monitoring/fairness_table.csv")


if __name__ == "__main__":
    main()