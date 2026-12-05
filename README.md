# Prédiction explicable du risque de défaut de crédit

Pipeline MLOps + XAI : XGBoost, SHAP (TreeExplainer), MLflow, FastAPI, monitoring de la dérive des explications (PSI, KS, Evidently), CI GitHub Actions.
Jeu de données : German Credit (OpenML `credit-g`, téléchargé automatiquement au premier lancement).

## Démarrage en 3 commandes
```bash
pip install -r requirements.txt
python train.py
uvicorn app:app --reload
```
Swagger : http://localhost:8000/docs — MLflow : `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Architecture
```
Données -> train.py (XGBoost + SHAP) -> MLflow (modèle + explainer + summary plot)
        -> app.py (/predict + top-3 SHAP) -> monitoring/ (PSI + KS + Evidently sur les SHAP)
```

## API
`POST /predict`
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"features": {"checking_status": "<0", "duration": 36, "credit_history": "critical/other existing credit", "purpose": "new car", "credit_amount": 9000, "savings_status": "<100", "employment": "<1", "installment_commitment": 4, "personal_status": "male single", "other_parties": "none", "residence_since": 2, "property_magnitude": "no known property", "age": 24, "other_payment_plans": "none", "housing": "rent", "existing_credits": 1, "job": "skilled", "num_dependents": 1, "own_telephone": "none", "foreign_worker": "yes"}}'
```
Réponse : `default_probability`, `prediction`, `top_factors` (feature, value, shap, effect).
`POST /explain-text` : même entrée, renvoie en plus une explication en langage naturel (XAI + GenAI). Un LLM reformule les facteurs SHAP ; il ne décide de rien. Avec la variable d'environnement `ANTHROPIC_API_KEY` l'explication est rédigée par un LLM (`explanation_source: "llm"`), sinon une phrase modèle est renvoyée (`"template"`).
`GET /health` : état du service.

## Monitoring
```bash
python -m monitoring.drift_report
```
Simule une production dérivée (montants et durées en hausse), calcule PSI et KS sur les valeurs SHAP, écrit `monitoring/drift_table.csv` et `monitoring/evidently_report.html`.
Seuils PSI : < 0,1 stable ; 0,1 à 0,25 à surveiller ; > 0,25 dérive.

## Tests et CI
`pytest -v` vérifie : explainer rechargé = SHAP enregistrés, additivité SHAP, stabilité du top-5, API (probabilité + 3 facteurs), PSI.
`.github/workflows/ci.yml` : lint + entraînement + tests + rapport de dérive.

## Docker
```bash
docker build -t credit-xai . && docker run -p 8000:8000 credit-xai
```

## Captures d'écran
À placer dans `screenshots/` puis référencer ici : MLflow (run, registry), Swagger `/predict` et `/explain-text`, graphique SHAP, rapport Evidently, CI verte.
