"""XAI + GenAI : un LLM reformule les facteurs SHAP en langage naturel.

Le LLM ne décide de rien : la prédiction et les facteurs viennent du modèle
et de SHAP. Il ne fait que rédiger. Sans clé API, une explication par modèle
de phrase (template) est renvoyée, ce qui garde l'endpoint fonctionnel.
"""
import os

SYSTEM = (
    "Tu es un assistant de banque. Tu reformules en français, en 2 ou 3 phrases "
    "simples pour un client non technique, les facteurs fournis. Utilise UNIQUEMENT "
    "les informations données : n'invente aucun chiffre, aucun facteur, et ne "
    "donne aucun conseil. Ne dis pas que la décision est définitive."
)


def build_prompt(probability, prediction, factors):
    lines = [
        f"- {f['feature']} = {f['value']} -> {f['effect']} (SHAP {f['shap']:+.2f})"
        for f in factors
    ]
    return (
        f"Probabilité de défaut estimée : {probability:.0%}. Résultat : {prediction}.\n"
        "Principaux facteurs :\n" + "\n".join(lines)
    )


def template_explanation(probability, prediction, factors):
    parts = [f"{f['feature']} ({f['value']}) {f['effect']}" for f in factors]
    return (
        f"Le risque de défaut est estimé à {probability:.0%} ({prediction}). "
        "Les principaux éléments sont : " + " ; ".join(parts) + "."
    )


def explain_text(probability, prediction, factors):
    """Retourne (texte, source) avec source = 'llm' ou 'template'."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=key)
            msg = client.messages.create(
                model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
                max_tokens=300,
                system=SYSTEM,
                messages=[{"role": "user",
                           "content": build_prompt(probability, prediction, factors)}],
            )
            return msg.content[0].text.strip(), "llm"
        except Exception as e:  # réseau, clé invalide, quota...
            print("LLM indisponible, repli sur le template :", e)
    return template_explanation(probability, prediction, factors), "template"
