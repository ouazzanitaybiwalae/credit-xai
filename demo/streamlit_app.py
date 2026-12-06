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

RED, GREEN, GREY, BLUE = "#B42318", "#067647", "#64748B", "#1D4ED8"

st.set_page_config(page_title="Risque de défaut de crédit", layout="wide")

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
    ("Crédit demandé", ["credit_amount", "duration", "purpose", "installment_commitment",
                           "other_parties"]),
    ("Situation financière", ["checking_status", "savings_status", "credit_history",
                                 "existing_credits", "other_payment_plans",
                                 "property_magnitude"]),
    ("Profil du client", ["age", "personal_status", "employment", "job", "num_dependents",
                             "foreign_worker"]),
    ("Logement et contact", ["housing", "residence_since", "own_telephone"]),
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
    "Client moyen": {},
    "Client à risque (rapport)": {
        "checking_status": "<0", "duration": 36, "credit_history": "critical/other existing credit",
        "purpose": "new car", "credit_amount": 9000, "savings_status": "<100",
        "employment": "<1", "installment_commitment": 4, "personal_status": "male single",
        "other_parties": "none", "residence_since": 2, "property_magnitude": "no known property",
        "age": 24, "other_payment_plans": "none", "housing": "rent", "existing_credits": 1,
        "job": "skilled", "num_dependents": 1, "own_telephone": "none", "foreign_worker": "yes",
    },
    "Client peu risqué (rapport)": {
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


@st.cache_data(ttl=30)
def mlflow_info():
    """Lit l'état réel de MLflow (run du modèle « champion » + registre) ; None si absent."""
    db = ROOT / "mlflow.db"
    if not db.exists():
        return None
    try:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
        client = mlflow.MlflowClient()
        try:  # même résolution que l'API (USE_REGISTRY=1) et que les tests
            champion = int(client.get_model_version_by_alias("credit-risk", "champion").version)
        except Exception:
            champion = None
        versions = client.search_model_versions("name='credit-risk'")
        if champion is not None:
            run_id = client.get_model_version("credit-risk", str(champion)).run_id
        else:
            exp = client.get_experiment_by_name("credit-xai")
            run_id = client.search_runs([exp.experiment_id],
                                        order_by=["attributes.start_time DESC"],
                                        max_results=1)[0].info.run_id
        run = client.get_run(run_id)
        names = {a.path for a in client.list_artifacts(run_id)}
        try:  # même vérification que tests/test_mlflow_registry.py
            explainer_files = [a.path for a in client.list_artifacts(run_id, "explainer")]
        except Exception:
            explainer_files = []
        return {
            "run_id": run_id,
            "auc": run.data.metrics.get("auc"),
            "params": dict(run.data.params),
            "artifacts": sorted(names),
            "explainer_logged": any(p.endswith("MLmodel") for p in explainer_files),
            "n_versions": len(versions),
            "champion": champion,
        }
    except Exception:
        return None


def style_ax(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9)


def shap_chart(features, X, sv, n=8):
    order = np.argsort(-np.abs(sv))[:n][::-1]
    labels = [f"{fr_name(X.columns[i])} : {fr_value(X.columns[i], features[X.columns[i]])}"
              for i in order]
    vals = [float(sv[i]) for i in order]
    span = max(abs(v) for v in vals) or 1.0
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(labels, vals, color=[RED if v > 0 else GREEN for v in vals], height=0.6)
    ax.axvline(0, color="#94A3B8", lw=1)
    for y, v in enumerate(vals):
        ax.text(v + (0.03 if v >= 0 else -0.03) * span, y, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.set_xlim(-span * 1.4, span * 1.3)
    ax.set_xlabel("Contribution SHAP (log-odds) : rouge = augmente le risque, vert = le réduit",
                  fontsize=8.5)
    style_ax(ax)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- en-tête
st.title("Prédiction explicable du risque de défaut de crédit")
st.caption("German Credit Dataset · XGBoost · SHAP · MLflow · FastAPI · "
           "surveillance de la dérive des explications")

# --------------------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Profil du client")
    st.selectbox("Profil prédéfini", list(PRESETS), key="preset", on_change=apply_preset)
    features = {}
    for title, cols in GROUPS:
        with st.expander(title, expanded=title == "Crédit demandé"):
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

tab_local, tab_global, tab_drift, tab_mlops = st.tabs([
    "Explication locale", "Explication globale", "Dérive des explications",
    "Intégration MLOps"])

# --------------------------------------------------------------------------- explication locale
with tab_local:
    try:
        X, proba, sv, base = evaluate(features)
        risky = proba > 0.5
        label = "défaut" if risky else "pas de défaut"
        order = np.argsort(-np.abs(sv))
        top3 = [{"feature": str(X.columns[i]), "value": features[str(X.columns[i])],
                 "encoded_value": float(X.iloc[0, i]), "shap": float(sv[i]),
                 "effect": "augmente le risque" if sv[i] > 0 else "réduit le risque"}
                for i in order[:3]]

        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilité de défaut", f"{proba:.1%}")
        m2.metric("Décision (seuil 50 %)", "Défaut probable" if risky else "Pas de défaut")
        m3.metric("Facteur principal", fr_name(top3[0]["feature"]))
        st.progress(min(max(proba, 0.0), 1.0))

        left, right = st.columns([1, 1.3], gap="large")
        with left:
            st.markdown("**Trois facteurs dominants**")
            st.dataframe(pd.DataFrame([{
                "Variable": fr_name(f["feature"]),
                "Valeur": fr_value(f["feature"], f["value"]),
                "Effet": "Augmente" if f["shap"] > 0 else "Réduit",
                "SHAP": f"{f['shap']:+.2f}"} for f in top3]), hide_index=True)

            st.markdown("**Explication en langage naturel (XAI + GenAI)**")
            payload = json.dumps(features, sort_keys=True, default=str).encode()
            sig = hashlib.md5(payload).hexdigest()
            if st.button("Générer l'explication"):
                text, source = explain_text(proba, label, top3)
                st.session_state["nl"] = (sig, text, source)
            nl = st.session_state.get("nl")
            if nl and nl[0] == sig:
                st.write(nl[1])
                st.caption("Texte rédigé par un LLM puis vérifié (chiffres et formulations)."
                           if nl[2] == "llm" else
                           "Phrase modèle (aucune clé API configurée). Le LLM ne décide de rien.")
        with right:
            st.markdown("**Contribution des principales variables**")
            st.pyplot(shap_chart(features, X, sv))
            total = float(np.sum(sv))
            recon = 1 / (1 + np.exp(-(base + total)))
            ok = abs(recon - proba) < 1e-3
            st.caption(f"Base {base:+.2f} + contributions {total:+.2f} = {base + total:+.2f} "
                       f"log-odds, soit {recon:.1%}"
                       + (" (additivité vérifiée)." if ok else " : écart avec le modèle."))

        with st.expander("Réponse équivalente de l'endpoint /predict"):
            st.json({"default_probability": round(proba, 4), "prediction": label,
                     "top_factors": [{**f, "shap": round(f["shap"], 4)} for f in top3]})
    except Exception as e:  # la démo ne doit jamais afficher une trace brute
        st.error(f"Évaluation impossible : {e}")

# --------------------------------------------------------------------------- explication globale
with tab_global:
    sv_path, x_path = ROOT / "artifacts" / "shap_ref.npy", ROOT / "artifacts" / "X_ref.csv"
    if sv_path.exists() and x_path.exists():
        sv_ref, x_ref = np.load(sv_path), pd.read_csv(x_path)
        imp = pd.Series(np.abs(sv_ref).mean(0), index=x_ref.columns).sort_values().tail(10)
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown("**Importance globale (moyenne des |SHAP|, jeu de test)**")
            fig, ax = plt.subplots(figsize=(5.5, 4))
            ax.barh([fr_name(c) for c in imp.index], imp.values, color=BLUE, height=0.6)
            style_ax(ax)
            fig.tight_layout()
            st.pyplot(fig)
        with g2:
            if (ROOT / "shap_summary.png").exists():
                st.markdown("**Summary plot**")
                st.image(str(ROOT / "shap_summary.png"))
        st.caption("SHAP décrit comment le modèle utilise les variables, pas une relation "
                   "causale. L'âge, la situation personnelle et le statut de travailleur "
                   "étranger sont des variables sensibles : un usage réel exigerait un audit "
                   "des biais.")
    else:
        st.warning("Artefacts introuvables : lancez d'abord `python train.py`.")
    comp = ROOT / "monitoring" / "model_comparison.csv"
    if comp.exists():
        st.markdown("**Comparaison de modèles**")
        st.dataframe(pd.read_csv(comp), hide_index=True)

# --------------------------------------------------------------------------- dérive
with tab_drift:
    path = ROOT / "monitoring" / "drift_table.csv"
    if path.exists():
        d = pd.read_csv(path)
        m1, m2, m3 = st.columns(3)
        m1.metric("En dérive (PSI SHAP > 0,25)", int((d["status_shap"] == "DÉRIVE").sum()))
        m2.metric("À surveiller (0,1 à 0,25)", int((d["status_shap"] == "surveiller").sum()))
        m3.metric("Stables", int((d["status_shap"] == "ok").sum()))

        top = d.sort_values("psi_shap", ascending=False).head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 4))
        y = np.arange(len(top))
        ax.barh(y + 0.2, top["psi_shap"], height=0.4, color=RED, label="PSI des SHAP")
        ax.barh(y - 0.2, top["psi_input"], height=0.4, color=GREY, label="PSI des entrées")
        ax.axvline(0.1, color="#B45309", ls="--", lw=1)
        ax.axvline(0.25, color=RED, ls="--", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([fr_name(c) for c in top["feature"]], fontsize=9)
        ax.legend(fontsize=9, frameon=False)
        style_ax(ax)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("PSI et test de Kolmogorov-Smirnov entre les SHAP de référence (jeu de test) "
                   "et ceux de la période observée. Seuils du PSI : < 0,1 stable · 0,1 à 0,25 "
                   "à surveiller · > 0,25 dérive. Source : monitoring/drift_table.csv.")

        hidden = d[(d["psi_shap"] > 0.25) & (d["psi_input"] < 0.1)]["feature"].tolist()
        if hidden:
            st.info("Dérive visible uniquement dans les explications (entrées stables) : "
                    + ", ".join(fr_name(c) for c in hidden) + ".")

        shown = d.rename(columns={"feature": "variable", "psi_input": "PSI entrées",
                                  "psi_shap": "PSI SHAP", "ks_stat": "KS",
                                  "ks_pvalue": "p-value KS", "status_shap": "statut"})
        shown["variable"] = shown["variable"].map(fr_name)
        paint = {"DÉRIVE": "background-color:#FEE4E2", "surveiller": "background-color:#FEF0C7",
                 "ok": "background-color:#D1FADF"}
        st.dataframe(shown.style.map(lambda v: paint.get(v, ""), subset=["statut"])
                     .format({"PSI entrées": "{:.3f}", "PSI SHAP": "{:.3f}", "KS": "{:.3f}",
                              "p-value KS": "{:.3g}"}), hide_index=True)
        report = ROOT / "monitoring" / "evidently_report.html"
        if report.exists():
            st.download_button("Télécharger le rapport Evidently", report.read_bytes(),
                               file_name="evidently_report.html", mime="text/html")
    else:
        st.warning("Aucun rapport de dérive : lancez `python -m monitoring.drift_report`.")

# --------------------------------------------------------------------------- MLOps
with tab_mlops:
    info = mlflow_info()
    st.markdown("**Source du modèle servi par l'API**")
    st.write(SOURCE)
    if info is None:
        st.warning("MLflow indisponible : lancez `python train.py` depuis la racine du projet.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("AUC (jeu de test)", f"{info['auc']:.3f}" if info["auc"] else "n/d")
        k2.metric("Versions dans le registre", info["n_versions"])
        k3.metric("Version « champion »",
                  f"v{info['champion']}" if info["champion"] else "aucune")

        arts = info["artifacts"]
        checks = [
            ("Hyperparamètres et AUC journalisés",
             bool(info["params"]) and info["auc"] is not None),
            ("Graphique SHAP global (shap_summary.png)", "shap_summary.png" in arts),
            ("Importance globale (global_importance.json)", "global_importance.json" in arts),
            ("Modèle enregistré dans le registre (credit-risk)", info["n_versions"] > 0),
            ("Explainer consigné avec le modèle (mlflow.shap)", info["explainer_logged"]),
            ("Bundle encodeur + explainer + SHAP de référence", "bundle" in arts),
        ]
        st.markdown("**Exigences de l'énoncé vérifiées sur le dernier run**")
        st.dataframe(pd.DataFrame([{"Exigence": a, "Statut": "Oui" if ok else "Non"}
                                   for a, ok in checks]), hide_index=True)
        st.caption(f"Run du modèle servi (alias champion) : {info['run_id']}")

    st.markdown("**API FastAPI**")
    st.dataframe(pd.DataFrame([
        {"Endpoint": "POST /predict", "Rôle": "Probabilité de défaut, décision, top-3 SHAP"},
        {"Endpoint": "POST /explain-text", "Rôle": "Même réponse + explication en langage naturel"},
        {"Endpoint": "GET /health", "Rôle": "État du service"},
        {"Endpoint": "GET /model-info", "Rôle": "Source du modèle et nombre de variables"},
    ]), hide_index=True)