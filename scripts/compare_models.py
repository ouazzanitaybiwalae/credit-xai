"""Compare XGBoost et LightGBM : performance ET concordance des explications SHAP.

Question : deux modèles de performance proche donnent-ils les mêmes explications ?
Usage : python -m scripts.compare_models
"""
import mlflow
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data import build_encoder, load_data

SEUIL_SPEARMAN = 0.8  # concordance globale
SEUIL_LOCAL = 0.6  # recouvrement moyen des top-3 par client


def shap_values(model, X):
    """SHAP en log-odds, format (n, d), quelle que soit la version de shap."""
    sv = shap.TreeExplainer(model).shap_values(X)
    if isinstance(sv, list):  # anciennes versions : une matrice par classe
        sv = sv[1]
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def agreement(sv_a: np.ndarray, sv_b: np.ndarray, cols) -> dict:
    """Mesures de concordance entre deux matrices SHAP (même clients, mêmes variables)."""
    imp_a, imp_b = np.abs(sv_a).mean(0), np.abs(sv_b).mean(0)
    rho = float(spearmanr(imp_a, imp_b).statistic)
    top5_a, top5_b = set(np.argsort(-imp_a)[:5]), set(np.argsort(-imp_b)[:5])
    ta, tb = np.argsort(-np.abs(sv_a), axis=1)[:, :3], np.argsort(-np.abs(sv_b), axis=1)[:, :3]
    overlap = np.array([len(set(a) & set(b)) / 3 for a, b in zip(ta, tb)])
    return {
        "spearman_importance": rho,
        "top5_overlap": len(top5_a & top5_b) / 5,
        "local_top3_overlap": float(overlap.mean()),
        "local_top3_identical": float((overlap == 1).mean()),
        "same_top1_global": bool(np.argmax(imp_a) == np.argmax(imp_b)),
        "top1_a": cols[int(np.argmax(imp_a))],
        "top1_b": cols[int(np.argmax(imp_b))],
    }


def verdict(m: dict) -> str:
    ok = m["spearman_importance"] >= SEUIL_SPEARMAN and m["local_top3_overlap"] >= SEUIL_LOCAL
    return "concordantes" if ok else "divergentes"


def run_comparison(n_estimators: int = 200, log_mlflow: bool = True) -> dict:
    X, y = load_data()
    Xe = build_encoder(X).fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(
        Xe, y, test_size=0.3, stratify=y, random_state=42)

    common = {"n_estimators": n_estimators, "max_depth": 3, "learning_rate": 0.05,
              "subsample": 0.8, "random_state": 42}
    models = {
        "xgboost": xgb.XGBClassifier(**common),
        "lightgbm": LGBMClassifier(**common, subsample_freq=1, verbose=-1),
    }
    perf, svs = {}, {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        perf[name] = {"auc": float(roc_auc_score(y_te, p)),
                      "brier": float(brier_score_loss(y_te, p))}
        svs[name] = shap_values(m, X_te)

    agr = agreement(svs["xgboost"], svs["lightgbm"], list(X_te.columns))
    res = {"performance": perf, "agreement": agr, "verdict": verdict(agr)}

    if log_mlflow:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("credit-xai-compare")
        for name in models:
            with mlflow.start_run(run_name=name):
                mlflow.log_params(common)
                mlflow.log_metrics(perf[name])
        with mlflow.start_run(run_name="shap_agreement"):
            mlflow.log_metrics({k: float(v) for k, v in agr.items()
                                if isinstance(v, (int, float))})
            mlflow.set_tag("verdict", res["verdict"])
    return res


def main():
    res = run_comparison()
    rows = [{"modèle": n, **v} for n, v in res["performance"].items()]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nConcordance des explications SHAP :")
    for k, v in res["agreement"].items():
        print(f"  {k:24s} {v:.3f}" if isinstance(v, float) else f"  {k:24s} {v}")
    print(f"\nVerdict : explications {res['verdict']} "
          f"(seuils : Spearman >= {SEUIL_SPEARMAN}, recouvrement top-3 >= {SEUIL_LOCAL})")
    pd.DataFrame(rows).to_csv("monitoring/model_comparison.csv", index=False)


if __name__ == "__main__":
    main()