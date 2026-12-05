import sys
import types

import pytest

from src.genai import (
    explain_text,
    extract_numbers,
    faithfulness_violations,
    template_explanation,
)

FACTORS = [
    {"feature": "credit_amount", "value": 9000, "effect": "augmente le risque", "shap": 0.66},
    {"feature": "checking_status", "value": "<0", "effect": "augmente le risque", "shap": 0.64},
    {"feature": "duration", "value": 36, "effect": "augmente le risque", "shap": 0.57},
]
P = 0.8865


def test_extract_numbers_handles_french_formats():
    assert extract_numbers("9 000 euros, 88,7 % et 36 mois") == [9000.0, 88.7, 36.0]


def test_template_is_faithful():
    text = template_explanation(P, "défaut", FACTORS)
    assert faithfulness_violations(text, P, FACTORS) == []


def test_faithful_natural_text_passes():
    text = ("Votre risque de défaut est estimé à 89 %. Le montant de 9 000 et "
            "une durée de 36 mois augmentent ce risque.")
    assert faithfulness_violations(text, P, FACTORS) == []


def test_invented_number_is_detected():
    text = "Votre risque est de 45 % à cause d'un montant de 12000."
    problems = faithfulness_violations(text, P, FACTORS)
    assert any("45" in p for p in problems) and any("12000" in p for p in problems)


def test_advice_and_definitive_wording_detected():
    for bad in ("Nous vous conseillons de réduire le montant.",
                "Cette décision est définitive."):
        assert faithfulness_violations(bad, P, FACTORS)


def _fake_anthropic(reply):
    class Msg:
        content = [types.SimpleNamespace(text=reply)]

    class Client:
        def __init__(self, api_key=None):
            self.messages = types.SimpleNamespace(create=lambda **kw: Msg())

    return types.SimpleNamespace(Anthropic=Client)


def test_llm_text_accepted_when_faithful(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    reply = "Le risque est de 89 %, surtout à cause du montant (9000) et de la durée (36)."
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic(reply))
    text, source = explain_text(P, "défaut", FACTORS)
    assert source == "llm" and text == reply


def test_hallucinating_llm_falls_back_to_template(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    reply = "Le risque est de 45 %. Nous vous conseillons de patienter."
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic(reply))
    text, source = explain_text(P, "défaut", FACTORS)
    assert source == "template" and "45" not in text


@pytest.mark.parametrize("p", [0.05, 0.5, 0.99])
def test_template_faithful_for_any_probability(p):
    assert faithfulness_violations(template_explanation(p, "x", FACTORS), p, FACTORS) == []