"""Dérive des explications : PSI + KS sur les valeurs SHAP, rapport Evidently.

Usage : python -m monitoring.drift_report
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from monitoring.psi import psi


def flag(v):
    return "DÉRIVE" if v > 0.25 else "surveiller" if v > 0.1 else "ok"


def production_data(X_ref, explainer, from_logs):
    if from_logs:
        path = os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")
        rows = [json.loads(line) for line in open(path)]
        if len(rows) < 30:
            raise SystemExit(f"Seulement {len(rows)} prédictions loguées (minimum 30).")
        X_prod = pd.DataFrame([r["x"] for r in rows], columns=X_ref.columns)
        return X_prod, np.array([r["shap"] for r in rows])
    # Production simulée : montants et durées en hausse (contexte de récession)
    X_prod = X_ref.copy()
    X_prod["credit_amount"] = X_prod["credit_amount"] * 1.6
    X_prod["duration"] = X_prod["duration"] + 12
    return X_prod, explainer.shap_values(X_prod)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-logs", action="store_true")
    ap.add_argument("--fail-on-drift", action="store_true")
    args = ap.parse_args()

    explainer = joblib.load("artifacts/explainer.joblib")
    X_ref = pd.read_csv("artifacts/X_ref.csv")
    sv_ref = np.load("artifacts/shap_ref.npy")
    X_prod, sv_prod = production_data(X_ref, explainer, args.from_logs)

    rows = []
    for i, c in enumerate(X_ref.columns):
        p_in = psi(X_ref[c], X_prod[c])
        p_sh = psi(sv_ref[:, i], sv_prod[:, i])
        ks = ks_2samp(sv_ref[:, i], sv_prod[:, i])
        rows.append((c, p_in, p_sh, ks.statistic, ks.pvalue))
    df = pd.DataFrame(rows, columns=["feature", "psi_input", "psi_shap",
                                     "ks_stat", "ks_pvalue"])
    df["status_shap"] = df["psi_shap"].apply(flag)
    df = df.sort_values("psi_shap", ascending=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    df.to_csv("monitoring/drift_table.csv", index=False)

    # Rapport Evidently (compatible anciennes et nouvelles versions)
    ref_df = pd.DataFrame(sv_ref, columns=X_ref.columns)
    cur_df = pd.DataFrame(sv_prod, columns=X_ref.columns)
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
        Report([DataDriftPreset()]).run(
            reference_data=ref_df, current_data=cur_df
        ).save_html("monitoring/evidently_report.html")
    except ImportError:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        Report([DataDriftPreset()]).run(
            current_data=cur_df, reference_data=ref_df
        ).save_html("monitoring/evidently_report.html")
    print("Rapport : monitoring/evidently_report.html")
    
    if args.fail_on_drift and (df["status_shap"] == "DÉRIVE").any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
