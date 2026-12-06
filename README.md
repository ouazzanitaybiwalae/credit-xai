# Prédiction explicable du risque de défaut de crédit

Mini-projet MLOps et Cloud computing, ENSAM Rabat (filière INDIA, Pr. El Qadi).

Un modèle XGBoost prédit le risque de défaut sur le German Credit Dataset (OpenML `credit-g`, 1 000 clients, 20 variables). Chaque prédiction est accompagnée d'une explication SHAP, et cette explication fait partie de la chaîne MLOps :

- elle est **journalisée dans MLflow** avec le modèle (graphique global, importance, explainer) ;
- elle est **exposée par l'API FastAPI** (probabilité de défaut + 3 facteurs dominants) ;
- elle est **surveillée dans le temps** (PSI, test de Kolmogorov-Smirnov, rapport Evidently) ;
- une extension **GenAI** reformule les facteurs en français, avec une vérification de fidélité avant affichage.

| AUC (300 clients de test) | Tests pytest | Modèle |
|---|---|---|
| 0,802 | 32 | XGBoost, 200 arbres, profondeur 3 |

## Démarrage en 3 commandes

```bash
pip install -r requirements.txt
python train.py
uvicorn app:app --reload
```

Python 3.11 (version utilisée par la CI). Le jeu de données est fourni dans `data/credit-g.csv`.
Swagger : <http://localhost:8000/docs> — MLflow : `mlflow ui --backend-store-uri sqlite:///mlflow.db`

### Démo Streamlit (optionnel)

```bash
pip install -r requirements-demo.txt
streamlit run demo/streamlit_app.py
```

Quatre onglets : explication locale, explication globale, dérive des explications, intégration MLOps (lue en direct dans MLflow). Prérequis : `python train.py`.

### Servir le modèle depuis le registre MLflow

Par défaut, l'API lit le dossier local `artifacts/`. Avec `USE_REGISTRY=1`, elle charge modèle, encodeur et explainer depuis le registre (alias `champion`) :

```bash
USE_REGISTRY=1 uvicorn app:app          # PowerShell : $env:USE_REGISTRY=1; uvicorn app:app
curl http://localhost:8000/model-info   # {"source": "registry:v4", "n_features": 20}
```

## Architecture

```
German Credit -> train.py (XGBoost + SHAP TreeExplainer)
                    |
                    v
   MLflow Tracking + Registry : paramètres, AUC, shap_summary.png,
   global_importance.json, modèle versionné (credit-risk, alias champion),
   explainer (mlflow.shap), bundle encodeur + explainer + SHAP de référence
                    |
                    v
   app.py (FastAPI) : /predict -> probabilité + top-3 SHAP
                    |  journal des explications (logs/predictions.jsonl)
                    v
   monitoring/ : PSI + KS + Evidently sur les valeurs SHAP
```

Chaque exécution de `train.py` enregistre une nouvelle version du modèle `credit-risk` et déplace l'alias `champion` dessus.

## API

| Méthode | Route | Rôle |
|---|---|---|
| POST | `/predict` | Probabilité de défaut, décision (seuil 0,5), 3 facteurs SHAP dominants |
| POST | `/explain-text` | Même réponse + explication en langage naturel (XAI + GenAI) |
| GET | `/model-info` | Source du modèle servi (`local` ou `registry:vN`), nombre de variables |
| GET | `/health` | État du service |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"features": {"checking_status": "<0", "duration": 36, "credit_history": "critical/other existing credit", "purpose": "new car", "credit_amount": 9000, "savings_status": "<100", "employment": "<1", "installment_commitment": 4, "personal_status": "male single", "other_parties": "none", "residence_since": 2, "property_magnitude": "no known property", "age": 24, "other_payment_plans": "none", "housing": "rent", "existing_credits": 1, "job": "skilled", "num_dependents": 1, "own_telephone": "none", "foreign_worker": "yes"}}'
```

Réponse : `default_probability`, `prediction`, `top_factors` (`feature`, `value` d'origine, `encoded_value`, `shap` en log-odds, `effect`).

Les 20 variables sont obligatoires et les modalités des variables catégorielles sont validées : une variable manquante ou une modalité inconnue renvoie une erreur 422.

**GenAI.** `/explain-text` demande à un LLM de reformuler les facteurs SHAP ; il ne décide de rien. Avec `ANTHROPIC_API_KEY` (modèle réglable par `ANTHROPIC_MODEL`), le texte est généré par le LLM (`explanation_source: "llm"`). Il est ensuite vérifié : aucun chiffre inventé, aucun conseil, aucune formulation du type « décision définitive ». Si la vérification échoue, ou sans clé, une phrase modèle est renvoyée (`"template"`).

## Résultats

### Explication globale

Variables les plus influentes (moyenne des |SHAP| sur le jeu de test) :

| Variable | Importance moyenne |
|---|---|
| `checking_status` | 0,674 |
| `duration` | 0,392 |
| `credit_amount` | 0,297 |
| `savings_status` | 0,265 |
| `purpose` | 0,224 |

![Summary plot SHAP](shap_summary.png)

### Explication locale

| Client | Probabilité | Décision | Facteur 1 | Facteur 2 | Facteur 3 |
|---|---|---|---|---|---|
| À risque : compte négatif, 36 mois, 9 000, 24 ans | 88,7 % | défaut | `credit_amount` = 9000 (+0,657) | `checking_status` = <0 (+0,644) | `duration` = 36 (+0,573) |
| Peu risqué : compte ≥ 200, 12 mois, 1 500, 45 ans | 11,6 % | pas de défaut | `savings_status` = >=1000 (−0,256) | `duration` = 12 (−0,233) | `installment_commitment` = 2 (−0,207) |

La variable `duration` apparaît dans les deux cas avec un effet opposé selon sa valeur : c'est ce qui distingue une explication locale d'une importance globale.

### Dérive des explications

```bash
python -m monitoring.drift_report                # production simulée
python -m monitoring.drift_report --from-logs    # production réelle, lue dans logs/predictions.jsonl
python -m monitoring.drift_report --fail-on-drift   # code de sortie 1 si une variable dérive
```

Référence : SHAP du jeu de test. Production simulée : montants ×1,6 et durées +12 mois. Le script calcule, variable par variable, le PSI des entrées, le PSI des SHAP et le test KS des SHAP, puis écrit `monitoring/drift_table.csv` et `monitoring/evidently_report.html`.
Seuils PSI : < 0,1 stable ; 0,1 à 0,25 à surveiller ; > 0,25 dérive.

Pour le trafic réel, l'API journalise chaque explication. `python -m scripts.simulate_traffic --n 100 --drift` envoie du trafic dérivé à l'API (minimum 30 prédictions pour `--from-logs`).

Résultat sur 100 prédictions : 4 variables en dérive, 12 à surveiller, 4 stables.

| Variable | PSI entrées | PSI SHAP | KS | p-value KS | Statut |
|---|---|---|---|---|---|
| `duration` | 2,553 | 2,383 | 0,399 | < 0,001 | dérive |
| `savings_status` | 0,146 | 1,080 | 0,284 | < 0,001 | dérive |
| `property_magnitude` | 0,008 | 0,284 | 0,107 | 0,105 | dérive |
| `personal_status` | 0,020 | 0,272 | 0,131 | 0,024 | dérive |
| `credit_amount` | 0,337 | 0,157 | 0,110 | 0,090 | à surveiller |

Lecture :
- `property_magnitude` et `personal_status` ont des entrées stables mais des SHAP en dérive : surveiller seulement les entrées n'aurait pas révélé ce changement.
- `credit_amount` dérive fortement en entrée mais modérément en SHAP : le modèle réagit peu à ce changement.
- Avec 100 prédictions, les statistiques sont sensibles au bruit (pour `property_magnitude`, le PSI conclut à une dérive mais pas le KS).

### Extensions

- **Équité** : `python -m monitoring.fairness_report` compare probabilité moyenne de défaut, part de refus et SHAP moyen par groupe (`age`, `foreign_worker`, `personal_status`), avec la règle des 4/5. Sortie : `monitoring/fairness_table.csv`. Un écart n'est pas une preuve de discrimination ; `personal_status` est une variable sensible et un usage réel exigerait un audit des biais.
- **Comparaison de modèles** : `python -m scripts.compare_models` compare XGBoost (AUC 0,802) et LightGBM (AUC 0,793) sur la performance et sur la concordance de leurs explications SHAP. Sortie : `monitoring/model_comparison.csv`.

## Tests et CI

```bash
pytest -v      # prérequis : python train.py
ruff check .
```

32 tests :

| Fichier | Ce qui est vérifié |
|---|---|
| `test_shap_consistency.py` | explainer rechargé = SHAP enregistrés, additivité SHAP, stabilité du top-5 |
| `test_mlflow_registry.py` | alias `champion`, modèle du registre = modèle local, explainer du bundle, saveur `mlflow.shap` journalisée |
| `test_api.py`, `test_api_validation.py` | probabilité + 3 facteurs, variable manquante ou modalité inconnue (422), `/model-info` |
| `test_psi.py` | PSI nul sur données identiques, détection d'un décalage |
| `test_genai.py`, `test_genai_faithfulness.py` | repli sans clé, détection des chiffres inventés et des conseils, repli quand le LLM hallucine |
| `test_fairness.py`, `test_compare_models.py` | cohérence des tables d'équité, concordance des explications entre modèles |

`.github/workflows/ci.yml` : lint (`ruff`), entraînement, tests, trafic simulé, rapport de dérive depuis les logs, équité, comparaison de modèles. Les rapports sont publiés comme artefacts du workflow.

## Docker

```bash
docker build -t credit-xai .
docker run -p 8000:8000 credit-xai
```

L'image entraîne le modèle au build puis sert l'API sur le port 8000.

## Structure du dépôt

```
train.py                 entraînement + SHAP + enregistrement MLflow
app.py                   API FastAPI
src/                     données et encodage (data.py), extension GenAI (genai.py)
monitoring/              psi.py, drift_report.py, fairness_report.py + rapports d'exemple
scripts/                 simulate_traffic.py, compare_models.py, report_numbers.py
demo/streamlit_app.py    démo
tests/                   pytest
notebooks/               exploration
screenshots/             captures d'écran
```

## Captures d'écran

**MLflow**

| | |
|---|---|
| ![Exécutions](screenshots/01b_mlflow_runs.png) Les quatre exécutions de `train.py`, une version du modèle chacune | ![Dernier run](screenshots/01_mlflow_run.png) Dernier run : AUC, hyperparamètres, modèle et explainer liés |
| ![Artefacts](screenshots/02a_mlflow_artefacts.png) Artefacts : `bundle`, `global_importance.json`, `shap_summary.png` | ![Registre](screenshots/03_mlflow_registre.png) Registre `credit-risk`, alias `champion` |

**API**

| | |
|---|---|
| ![model-info](screenshots/04_model_info.png) `/model-info` : `registry:v4`, 20 variables | |
| ![Client à risque](screenshots/05_predict_risque.png) `/predict`, client à risque : 88,7 % | ![Client peu risqué](screenshots/05b_predict_peu_risque.png) `/predict`, client peu risqué : 11,6 % |

**Démo Streamlit**

![Explication locale](screenshots/07_streamlit_local.png)
![Explication globale](screenshots/08_streamlit_global.png)
![Intégration MLOps](screenshots/10_streamlit_mlops.png)

<!-- À ajouter dans screenshots/ puis ici : /explain-text (06), onglet Dérive de la démo (09), rapport Evidently, CI verte. -->