"""Interface de démonstration : formulaire client -> probabilité, facteurs SHAP, texte généré.

Lancer depuis la racine du projet :  streamlit run demo/streamlit_app.py
(Si elle tombe en panne pendant la démo : Swagger sur /docs fait le même travail.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import CATS, EXPECTED, SOURCE, enc, explainer, model  # noqa: E402
from src.genai import explain_text  # noqa: E402

st.set_page_config(page_title="Risque de défaut de crédit", layout="wide")
st.title("Risque de défaut de crédit : prédiction explicable")
st.caption(f"Modèle chargé depuis : {SOURCE}")

REF = pd.read_csv("data/credit-g.csv").drop(columns="class")

with st.sidebar:
    st.header("Profil du client")
    features = {}
    for col in EXPECTED:
        if col in CATS:
            opts = list(CATS[col])
            default = opts.index(REF[col].mode()[0]) if REF[col].mode()[0] in opts else 0
            features[col] = st.selectbox(col, opts, index=default)
        else:
            lo, hi = int(REF[col].min()), int(REF[col].max())
            features[col] = st.number_input(col, lo, hi * 2, int(REF[col].median()))
    go = st.button("Évaluer le risque", type="primary")

if go:
    try:
        X = enc.transform(pd.DataFrame([features])[EXPECTED])
        proba = float(model.predict_proba(X)[0, 1])
        sv = explainer.shap_values(X)[0]
        label = "défaut" if proba > 0.5 else "pas de défaut"
        order = np.argsort(-np.abs(sv))
        top3 = [{"feature": X.columns[i], "value": features[X.columns[i]],
                 "shap": float(sv[i]),
                 "effect": "augmente le risque" if sv[i] > 0 else "réduit le risque"}
                for i in order[:3]]

        left, right = st.columns([1, 2])
        left.metric("Probabilité de défaut", f"{proba:.0%}")
        left.subheader(f"Décision : {label}")
        left.table(pd.DataFrame(top3).astype({"value": str}).set_index("feature"))

        top = order[:10][::-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh([X.columns[i] for i in top], [sv[i] for i in top],
                color=["#d62728" if sv[i] > 0 else "#2ca02c" for i in top])
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("Contribution SHAP (rouge : augmente le risque)")
        right.pyplot(fig)

        text, source = explain_text(proba, label, top3)
        st.subheader("Explication en langage naturel")
        st.write(text)
        st.caption(f"Source du texte : {source} (le LLM ne décide de rien ; "
                   "son texte est vérifié avant affichage)")
    except Exception as e:  # la démo ne doit jamais afficher une trace brute
        st.error(f"Évaluation impossible : {e}")
else:
    st.info("Renseignez le profil à gauche, puis cliquez sur « Évaluer le risque ».")