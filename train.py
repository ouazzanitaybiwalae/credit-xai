"""Entraînement XGBoost + SHAP + enregistrement MLflow (modèle ET explainer)."""
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.shap
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data import build_encoder, load_data

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("credit-xai")


def main():
    X, y = load_data()
    enc = build_encoder(X)
    Xe = enc.fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(
        Xe, y, test_size=0.3, stratify=y, random_state=42)

    params = dict(n_estimators=200, max_depth=3, learning_rate=0.05,
                  subsample=0.8, random_state=42)

    with mlflow.start_run() as run:
        model = xgb.XGBClassifier(**params).fit(X_tr, y_tr)
        auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
        mlflow.log_params(params)
        mlflow.log_metric("auc", auc)

        # ---- SHAP ----
        explainer = shap.TreeExplainer(model)
        sv_ref = explainer.shap_values(X_te)  # référence pour le monitoring

        # Explication globale
        shap.summary_plot(sv_ref, X_te, show=False)
        mlflow.log_figure(plt.gcf(), "shap_summary.png")
        plt.savefig("shap_summary.png", bbox_inches="tight")
        plt.close()
        imp = pd.Series(np.abs(sv_ref).mean(0), index=X_te.columns)
        imp = imp.sort_values(ascending=False)
        mlflow.log_dict(imp.to_dict(), "global_importance.json")

        # Artefacts utilisés par l'API, les tests et le monitoring
        os.makedirs("artifacts", exist_ok=True)
        joblib.dump(enc, "artifacts/encoder.joblib")
        joblib.dump(explainer, "artifacts/explainer.joblib")
        model.save_model("artifacts/model.json")
        np.save("artifacts/shap_ref.npy", sv_ref)
        X_te.to_csv("artifacts/X_ref.csv", index=False)
        with open("artifacts/top_features.json", "w") as f:
            json.dump(imp.index.tolist(), f)
        mlflow.log_artifacts("artifacts", artifact_path="bundle")

                # Modèle versionné dans le registry + alias "champion" (consommé par l'API)
        info = mlflow.xgboost.log_model(model, "model",
                                        registered_model_name="credit-risk")
        version = str(info.registered_model_version)
        mlflow.MlflowClient().set_registered_model_alias(
            "credit-risk", "champion", version)

        # Explainer au format natif mlflow.shap (le rechargement peut échouer selon
        # les versions de shap/mlflow : le bundle joblib est la copie fiable)
        try:
            mlflow.shap.log_explainer(explainer, "explainer")
        except Exception as e:
            print("mlflow.shap.log_explainer a échoué :", e)

        with open("artifacts/run_info.json", "w") as f:
            json.dump({"run_id": run.info.run_id, "model_version": version}, f)

        print(f"AUC: {auc:.3f} | run: {run.info.run_id} | version: {version}")
        print("Top 5 variables:", imp.index[:5].tolist())


if __name__ == "__main__":
    main()
