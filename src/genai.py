"""XAI + GenAI : un LLM reformule les facteurs SHAP en langage naturel.

Le LLM ne décide de rien : la prédiction et les facteurs viennent du modèle
et de SHAP. Il ne fait que rédiger. Un garde-fou vérifie ensuite que le texte
reste fidèle aux faits fournis (aucun chiffre inventé, aucun conseil) ; sinon,
ou sans clé API, une explication par modèle de phrase (template) est renvoyée.
"""
import os
import re

SYSTEM = (
    "Tu es un assistant de banque. Tu reformules en français, en 2 ou 3 phrases "
    "simples pour un client non technique, les facteurs fournis. Utilise UNIQUEMENT "
    "les informations données : n'invente aucun chiffre, aucun facteur, et ne "
    "donne aucun conseil. Ne dis pas que la décision est définitive."
)

# Expressions interdites par le prompt (conseil, décision présentée comme définitive)
INTERDITS = re.compile(
    r"conseill|recommand|vous devriez|vous devez|nous vous sugg|je vous sugg|"
    r"définitiv|irrévocable",
    re.IGNORECASE,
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


def extract_numbers(text):
    """Tous les nombres d'un texte ('9 000' et '9000' valent 9000 ; '88,7' vaut 88.7)."""
    t = re.sub(r"(?<=\d)[\s\u00a0\u202f](?=\d{3}(?!\d))", "", str(text))
    return [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", t)]


def allowed_numbers(probability, factors):
    """Nombres que le texte a le droit de citer : ceux des faits fournis."""
    ok = {1.0, 2.0, 3.0}  # « 2 ou 3 facteurs », « le premier »
    ok |= {float(round(probability * 100)), round(probability * 100, 1)}
    for f in factors:
        ok.update(extract_numbers(f["value"]))
        ok |= {round(abs(f["shap"]), 2), round(f["shap"], 2)}
    return ok


def faithfulness_violations(text, probability, factors):
    """Liste des problèmes de fidélité du texte ; liste vide = texte fidèle."""
    problems = []
    ok = allowed_numbers(probability, factors)
    for n in extract_numbers(text):
        if not any(abs(n - a) < 1e-9 for a in ok):
            problems.append(f"nombre non fourni : {n:g}")
    for m in INTERDITS.finditer(text):
        problems.append(f"expression interdite : {m.group(0)!r}")
    return problems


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
            text = msg.content[0].text.strip()
            problems = faithfulness_violations(text, probability, factors)
            if not problems:
                return text, "llm"
            print("Texte LLM rejeté, repli sur le template :", problems)
        except Exception as e:  # réseau, clé invalide, quota...
            print("LLM indisponible, repli sur le template :", e)
    return template_explanation(probability, prediction, factors), "template"