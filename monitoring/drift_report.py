"""Dérive des explications : PSI + KS sur les valeurs SHAP, rapport Evidently.

Usage : python -m monitoring.drift_report
"""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from monitoring.psi import psi


def flag(v):
    return "DÉRIVE" if v > 0.25 else "surveiller" if v > 0.1 else "ok"


def main():
    explainer = joblib.load("artifacts/explainer.joblib")
    X_ref = pd.read_csv("artifacts/X_ref.csv")
    sv_ref = np.load("artifacts/shap_ref.npy")

    # Production simulée : montants et durées en hausse (contexte de récession)
    X_prod = X_ref.copy()
    X_prod["credit_amount"] = X_prod["credit_amount"] * 1.6
    X_prod["duration"] = X_prod["duration"] + 12
    sv_prod = explainer.shap_values(X_prod)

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


if __name__ == "__main__":
    main()
