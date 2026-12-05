"""Interface de démonstration : prédiction explicable du risque de défaut de crédit.

Lancer depuis la racine du projet :  streamlit run demo/streamlit_app.py
(Prérequis : python train.py. Si la démo tombe en panne : Swagger sur /docs fait le même travail.)
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import CATS, EXPECTED, SOURCE, enc, explainer, model  # noqa: E402
from src.genai import explain_text  # noqa: E402

RED, GREEN, GREY, BLUE = "#E4572E", "#2E9E6B", "#64748B", "#2563EB"

st.set_page_config(page_title="Risque de défaut de crédit", page_icon="🏦", layout="wide")

# --------------------------------------------------------------------------- libellés
FEATURE_FR = {
    "checking_status": "Compte courant", "duration": "Durée du crédit",
    "credit_history": "Historique de crédit", "purpose": "Objet du crédit",
    "credit_amount": "Montant du crédit", "savings_status": "Épargne",
    "employment": "Ancienneté emploi", "installment_commitment": "Taux d'effort (1-4)",
    "personal_status": "Situation personnelle", "other_parties": "Autres intervenants",
    "residence_since": "Ancienneté résidence (1-4)", "property_magnitude": "Patrimoine",
    "age": "Âge", "other_payment_plans": "Autres crédits", "housing": "Logement",
    "existing_credits": "Crédits existants", "job": "Emploi",
    "num_dependents": "Personnes à charge", "own_telephone": "Téléphone",
    "foreign_worker": "Travailleur étranger",
}
VALUE_FR = {
    "checking_status": {"<0": "< 0 DM (négatif)", "0<=X<200": "0 à 200 DM", ">=200": "≥ 200 DM",
                        "no checking": "Pas de compte courant"},
    "savings_status": {"<100": "< 100 DM", "100<=X<500": "100 à 500 DM",
                       "500<=X<1000": "500 à 1000 DM", ">=1000": "≥ 1000 DM",
                       "no known savings": "Épargne inconnue / aucune"},
    "credit_history": {"all paid": "Crédits remboursés (cette banque)",
                       "critical/other existing credit": "Historique critique / autres crédits",
                       "delayed previously": "Retards de paiement passés",
                       "existing paid": "Crédits en cours remboursés normalement",
                       "no credits/all paid": "Aucun crédit / tout remboursé"},
    "purpose": {"business": "Entreprise", "domestic appliance": "Électroménager",
                "education": "Études", "furniture/equipment": "Meubles / équipement",
                "new car": "Voiture neuve", "other": "Autre", "radio/tv": "Radio / TV",
                "repairs": "Réparations", "retraining": "Reconversion",
                "used car": "Voiture d'occasion"},
    "employment": {"<1": "< 1 an", "1<=X<4": "1 à 4 ans", "4<=X<7": "4 à 7 ans",
                   ">=7": "≥ 7 ans", "unemployed": "Sans emploi"},
    "personal_status": {"female div/dep/mar": "Femme (divorcée / séparée / mariée)",
                        "male div/sep": "Homme divorcé / séparé",
                        "male mar/wid": "Homme marié / veuf",
                        "male single": "Homme célibataire"},
    "other_parties": {"none": "Aucun", "co applicant": "Co-demandeur", "guarantor": "Garant"},
    "property_magnitude": {"car": "Voiture", "life insurance": "Assurance-vie",
                           "no known property": "Aucun bien connu", "real estate": "Immobilier"},
    "other_payment_plans": {"bank": "Banque", "none": "Aucun", "stores": "Magasins"},
    "housing": {"for free": "Logé gratuitement", "own": "Propriétaire", "rent": "Locataire"},
    "job": {"high qualif/self emp/mgmt": "Très qualifié / indépendant / cadre",
            "skilled": "Qualifié",
            "unemp/unskilled non res": "Sans emploi / non qualifié non résident",
            "unskilled resident": "Non qualifié résident"},
    "own_telephone": {"none": "Non", "yes": "Oui"},
    "foreign_worker": {"yes": "Oui", "no": "Non"},
}
UNITS = {"duration": " mois", "credit_amount": " DM", "age": " ans"}
GROUPS = [
    ("💶 Crédit demandé", ["credit_amount", "duration", "purpose", "installment_commitment",
                           "other_parties"]),
    ("🏦 Situation financière", ["checking_status", "savings_status", "credit_history",
                                 "existing_credits", "other_payment_plans",
                                 "property_magnitude"]),
    ("👤 Profil du client", ["age", "personal_status", "employment", "job", "num_dependents",
                             "foreign_worker"]),
    ("🏠 Logement et contact", ["housing", "residence_since", "own_telephone"]),
]


def fr_name(col):
    return FEATURE_FR.get(col, col)


def fr_value(col, v):
    if col in VALUE_FR:
        return VALUE_FR[col].get(str(v), str(v))
    return f"{v:,}".replace(",", " ") + UNITS.get(col, "")


# --------------------------------------------------------------------------- données
@st.cache_data
def load_ref():
    return pd.read_csv(ROOT / "data" / "credit-g.csv").drop(columns="class")


REF = load_ref()
OPTIONS = {c: [str(o) for o in CATS[c]] for c in CATS}
DEFAULTS = {}
for _c in EXPECTED:
    if _c in CATS:
        _m = str(REF[_c].mode()[0])
        DEFAULTS[_c] = _m if _m in OPTIONS[_c] else OPTIONS[_c][0]
    else:
        DEFAULTS[_c] = int(REF[_c].median())
DEFAULTS["credit_amount"] = int(round(DEFAULTS["credit_amount"] / 50) * 50)

BOUNDS = {c: (int(REF[c].min()), int(REF[c].max()), 1) for c in EXPECTED if c not in CATS}
BOUNDS["credit_amount"] = (250, 20000, 50)
BOUNDS["age"] = (18, 80, 1)

PRESETS = {
    "Client moyen (valeurs les plus fréquentes)": {},
    "Client à risque (exemple du rapport)": {
        "checking_status": "<0", "duration": 36, "credit_history": "critical/other existing credit",
        "purpose": "new car", "credit_amount": 9000, "savings_status": "<100",
        "employment": "<1", "installment_commitment": 4, "personal_status": "male single",
        "other_parties": "none", "residence_since": 2, "property_magnitude": "no known property",
        "age": 24, "other_payment_plans": "none", "housing": "rent", "existing_credits": 1,
        "job": "skilled", "num_dependents": 1, "own_telephone": "none", "foreign_worker": "yes",
    },
    "Client peu risqué (exemple du rapport)": {
        "checking_status": ">=200", "duration": 12, "credit_amount": 1500, "age": 45,
        "savings_status": ">=1000", "installment_commitment": 2,
    },
}


def apply_preset():
    preset = PRESETS[st.session_state["preset"]]
    for c in EXPECTED:
        st.session_state[f"f_{c}"] = preset.get(c, DEFAULTS[c])


if "f_duration" not in st.session_state:
    st.session_state["preset"] = list(PRESETS)[0]
    apply_preset()


# --------------------------------------------------------------------------- calculs
def evaluate(features):
    X = enc.transform(pd.DataFrame([features])[EXPECTED])
    proba = float(model.predict_proba(X)[0, 1])
    sv = np.ravel(explainer.shap_values(X)[0])
    base = float(np.ravel(explainer.expected_value)[0])
    return X, proba, sv, base


def sweep(features, col, values):
    df = pd.DataFrame([features] * len(values))
    df[col] = values
    return model.predict_proba(enc.transform(df[EXPECTED]))[:, 1]


def style_ax(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9)


def shap_chart(features, X, sv):
    order = np.argsort(-np.abs(sv))[:10][::-1]
    labels = [f"{fr_name(X.columns[i])} = {fr_value(X.columns[i], features[X.columns[i]])}"
              for i in order]
    vals = [float(sv[i]) for i in order]
    span = max(abs(v) for v in vals) or 1.0
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(labels, vals, color=[RED if v > 0 else GREEN for v in vals])
    ax.axvline(0, color="#94A3B8", lw=1)
    for y, v in enumerate(vals):
        ax.text(v + (0.03 if v >= 0 else -0.03) * span, y, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.set_xlim(-span * 1.35, span * 1.35)
    ax.set_xlabel("Contribution SHAP (log-odds) : rouge = augmente le risque, vert = le réduit",
                  fontsize=9)
    style_ax(ax)
    fig.tight_layout()
    return fig


def whatif_chart(features, col, values, xlabel):
    probs = sweep(features, col, values)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot(values, probs * 100, color=BLUE, lw=2)
    ax.axhline(50, color=GREY, lw=1, ls="--")
    ax.scatter([features[col]], [sweep(features, col, [features[col]])[0] * 100],
               color=RED, zorder=3)
    ax.set_ylim(0, 100)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("Probabilité de défaut (%)", fontsize=9)
    style_ax(ax)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- en-tête
st.markdown(
    f"""
<div style="background:linear-gradient(90deg,#1E3A8A,{BLUE});padding:22px 28px;border-radius:12px;
color:white;margin-bottom:14px">
<div style="font-size:1.7rem;font-weight:700">🏦 Risque de défaut de crédit :
prédiction explicable</div>
<div style="opacity:.9;margin-top:4px">XGBoost · SHAP · MLflow · FastAPI · surveillance de la dérive
des explications</div></div>""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Profil du client")
    st.selectbox("Profil prédéfini", list(PRESETS), key="preset", on_change=apply_preset)
    features = {}
    for title, cols in GROUPS:
        with st.expander(title, expanded=title.startswith("💶")):
            for col in cols:
                if col not in EXPECTED:
                    continue
                if col in CATS:
                    features[col] = st.selectbox(
                        fr_name(col), OPTIONS[col], key=f"f_{col}",
                        format_func=lambda v, c=col: fr_value(c, v))
                else:
                    lo, hi, step = BOUNDS[col]
                    features[col] = st.slider(fr_name(col), lo, hi, step=step, key=f"f_{col}")
    for col in EXPECTED:  # variables non rangées dans un groupe (sécurité)
        if col not in features:
            features[col] = st.session_state.get(f"f_{col}", DEFAULTS[col])
    st.caption(f"Modèle chargé depuis : {SOURCE}")

tab_local, tab_global, tab_drift, tab_about = st.tabs([
    "🔎 Évaluer un client", "🌍 Explicabilité globale", "📈 Dérive des explications", "ℹ️ À propos"])

# --------------------------------------------------------------------------- onglet 1 : local
with tab_local:
    try:
        X, proba, sv, base = evaluate(features)
        risky = proba > 0.5
        label = "défaut" if risky else "pas de défaut"
        color = RED if risky else GREEN
        order = np.argsort(-np.abs(sv))
        top3 = [{"feature": str(X.columns[i]), "value": features[str(X.columns[i])],
                 "shap": float(sv[i]),
                 "effect": "augmente le risque" if sv[i] > 0 else "réduit le risque"}
                for i in order[:3]]

        c1, c2 = st.columns([1, 2])
        c1.metric("Probabilité de défaut", f"{proba:.1%}")
        c2.markdown(
            f"""<div style="border-left:8px solid {color};background:{color}14;padding:12px 18px;
border-radius:8px"><div style="font-size:.85rem;color:#475569">Décision du modèle (seuil 50 %)</div>
<div style="font-size:1.5rem;font-weight:700;color:{color}">
{'Défaut probable' if risky else 'Pas de défaut attendu'}</div></div>""",
            unsafe_allow_html=True)
        st.markdown(
            f"""<div style="position:relative;height:14px;background:#E2E8F0;border-radius:7px;
margin:14px 0 26px"><div style="width:{proba * 100:.1f}%;height:100%;background:{color};
border-radius:7px"></div><div style="position:absolute;left:50%;top:-4px;height:22px;
border-left:2px dashed #475569"></div><div style="position:absolute;left:50%;top:20px;
transform:translateX(-50%);font-size:11px;color:#475569">seuil 50 %</div></div>""",
            unsafe_allow_html=True)

        left, right = st.columns([1, 1.5])
        with left:
            st.subheader("Les 3 facteurs dominants")
            for f in top3:
                up = f["shap"] > 0
                st.markdown(
                    f"""<div style="border:1px solid #E2E8F0;border-radius:10px;padding:10px 14px;
margin-bottom:8px"><span style="color:{RED if up else GREEN};font-weight:700">
{'▲' if up else '▼'}</span> <b>{fr_name(f['feature'])}</b> : {fr_value(f['feature'], f['value'])}
<div style="font-size:.85rem;color:#475569">{f['effect']} · SHAP {f['shap']:+.2f}</div></div>""",
                    unsafe_allow_html=True)

            st.subheader("Explication en langage naturel")
            payload = json.dumps(features, sort_keys=True, default=str).encode()
            sig = hashlib.md5(payload).hexdigest()
            if st.button("Générer l'explication", type="primary"):
                text, source = explain_text(proba, label, top3)
                st.session_state["nl"] = (sig, text, source)
            nl = st.session_state.get("nl")
            if nl and nl[0] == sig:
                st.info(nl[1])
                st.caption(
                    "Rédigé par un LLM puis vérifié (aucun chiffre inventé, aucun conseil)."
                    if nl[2] == "llm" else
                    "Phrase modèle (aucune clé API configurée). Le LLM ne décide de rien.")
        with right:
            st.subheader("Contribution de chaque variable")
            st.pyplot(shap_chart(features, X, sv))

        with st.expander("🧮 Vérifier l'additivité SHAP"):
            total = float(np.sum(sv))
            logit = base + total
            recon = 1 / (1 + np.exp(-logit))
            st.write(f"Valeur de base (client moyen) : **{base:+.3f}** log-odds")
            st.write(f"Somme des contributions des {len(sv)} variables : **{total:+.3f}**")
            st.write(f"Sortie du modèle : **{logit:+.3f}** log-odds, soit **{recon:.1%}** de "
                     f"probabilité de défaut.")
            if abs(recon - proba) < 1e-3:
                st.success("Additivité vérifiée : base + contributions = sortie du modèle.")
            else:
                st.warning(f"Écart avec predict_proba ({proba:.1%}) : à investiguer.")

        with st.expander("🔀 Et si… ? Sensibilité de la décision"):
            w1, w2 = st.columns(2)
            w1.pyplot(whatif_chart(features, "duration", list(range(4, 73, 2)),
                                   "Durée du crédit (mois)"))
            w2.pyplot(whatif_chart(features, "credit_amount", list(range(250, 20001, 250)),
                                   "Montant du crédit (DM)"))
            st.caption("Point rouge : profil actuel. Les autres variables restent inchangées.")
    except Exception as e:  # la démo ne doit jamais afficher une trace brute
        st.error(f"Évaluation impossible : {e}")

# --------------------------------------------------------------------------- onglet 2 : global
with tab_global:
    st.subheader("Quelles variables pèsent le plus dans le modèle ?")
    sv_path, x_path = ROOT / "artifacts" / "shap_ref.npy", ROOT / "artifacts" / "X_ref.csv"
    if sv_path.exists() and x_path.exists():
        sv_ref, x_ref = np.load(sv_path), pd.read_csv(x_path)
        imp = pd.Series(np.abs(sv_ref).mean(0), index=x_ref.columns).sort_values().tail(10)
        g1, g2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.barh([fr_name(c) for c in imp.index], imp.values, color=BLUE)
        ax.set_xlabel("Moyenne des |SHAP| sur le jeu de test", fontsize=9)
        style_ax(ax)
        fig.tight_layout()
        g1.pyplot(fig)
        if (ROOT / "shap_summary.png").exists():
            g2.image(str(ROOT / "shap_summary.png"),
                     caption="Summary plot : chaque point est un client, la couleur donne la "
                             "valeur de la variable (rouge = élevée), la position l'effet "
                             "sur le risque.")
        st.caption("SHAP décrit comment le modèle utilise les variables, pas une relation "
                   "causale dans la réalité.")
    else:
        st.warning("Artefacts introuvables : lancez d'abord `python train.py`.")
    comp = ROOT / "monitoring" / "model_comparison.csv"
    if comp.exists():
        st.subheader("Comparaison de modèles")
        st.dataframe(pd.read_csv(comp), hide_index=True)

# --------------------------------------------------------------------------- onglet 3 : dérive
with tab_drift:
    st.subheader("Les explications changent-elles en production ?")
    path = ROOT / "monitoring" / "drift_table.csv"
    if path.exists():
        d = pd.read_csv(path)
        m1, m2, m3 = st.columns(3)
        m1.metric("En dérive (PSI SHAP > 0,25)", int((d["status_shap"] == "DÉRIVE").sum()))
        m2.metric("À surveiller (0,1 à 0,25)", int((d["status_shap"] == "surveiller").sum()))
        m3.metric("Stables", int((d["status_shap"] == "ok").sum()))

        top = d.sort_values("psi_shap", ascending=False).head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 4.6))
        y = np.arange(len(top))
        ax.barh(y + 0.2, top["psi_shap"], height=0.4, color=RED, label="PSI des SHAP")
        ax.barh(y - 0.2, top["psi_input"], height=0.4, color=GREY, label="PSI des entrées")
        ax.axvline(0.1, color="#F59E0B", ls="--", lw=1)
        ax.axvline(0.25, color=RED, ls="--", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([fr_name(c) for c in top["feature"]], fontsize=9)
        ax.legend(fontsize=9, frameon=False)
        style_ax(ax)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("Seuils du PSI : < 0,1 stable · 0,1 à 0,25 à surveiller · > 0,25 dérive.")

        hidden = d[(d["psi_shap"] > 0.25) & (d["psi_input"] < 0.1)]["feature"].tolist()
        if hidden:
            st.warning("Dérive visible uniquement dans les explications (entrées stables) : "
                       + ", ".join(fr_name(c) for c in hidden)
                       + ". Surveiller seulement les entrées ne l'aurait pas révélée.")

        shown = d.rename(columns={"feature": "variable", "psi_input": "PSI entrées",
                                  "psi_shap": "PSI SHAP", "ks_stat": "KS",
                                  "ks_pvalue": "p-value KS", "status_shap": "statut"})
        shown["variable"] = shown["variable"].map(fr_name)
        paint = {"DÉRIVE": "background-color:#FDE2DC", "surveiller": "background-color:#FEF3C7",
                 "ok": "background-color:#DCFCE7"}
        st.dataframe(shown.style.map(lambda v: paint.get(v, ""), subset=["statut"])
                     .format({"PSI entrées": "{:.3f}", "PSI SHAP": "{:.3f}", "KS": "{:.3f}",
                              "p-value KS": "{:.3g}"}), hide_index=True)

        report = ROOT / "monitoring" / "evidently_report.html"
        if report.exists():
            st.download_button("Télécharger le rapport Evidently (HTML)", report.read_bytes(),
                               file_name="evidently_report.html", mime="text/html")
    else:
        st.warning("Aucun rapport de dérive : lancez `python -m monitoring.drift_report`.")

# --------------------------------------------------------------------------- onglet 4 : à propos
with tab_about:
    st.subheader("Chaîne MLOps")
    st.markdown(
        "**Données** → **Entraînement + SHAP** → **MLflow** (tracking + registre) → "
        "**FastAPI** (`/predict`, `/explain-text`) → **Monitoring des explications** "
        "(PSI, KS, Evidently).")
    st.markdown(
        "- **Modèle** : XGBoost (200 arbres, profondeur 3) sur le German Credit Dataset "
        "(1000 clients, 20 variables).\n"
        "- **Explications** : SHAP TreeExplainer, valeurs en log-odds, additives.\n"
        "- **GenAI** : le LLM reformule, il ne décide de rien ; son texte est vérifié "
        "(chiffres et expressions interdites) avant affichage.\n"
        "- **Limites** : jeu de données de démonstration ; l'âge, la situation personnelle et le "
        "statut de travailleur étranger sont des variables sensibles, un système réel devrait "
        "être audité pour les biais.")