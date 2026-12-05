import numpy as np

from scripts.compare_models import agreement, run_comparison, verdict

COLS = [f"f{i}" for i in range(8)]


def test_agreement_identical_matrices():
    sv = np.random.RandomState(0).normal(size=(50, 8))
    m = agreement(sv, sv, COLS)
    assert m["spearman_importance"] == 1.0
    assert m["local_top3_overlap"] == 1.0 and m["local_top3_identical"] == 1.0
    assert verdict(m) == "concordantes"


def test_agreement_reversed_importance_is_divergent():
    rng = np.random.RandomState(1)
    base = rng.normal(size=(60, 8)) * np.arange(1, 9)  # importance croissante
    m = agreement(base, base[:, ::-1], COLS)  # colonnes inversées
    assert m["spearman_importance"] < 0
    assert verdict(m) == "divergentes"


def test_run_comparison_end_to_end():
    res = run_comparison(n_estimators=30, log_mlflow=False)
    for name in ("xgboost", "lightgbm"):
        assert 0.5 < res["performance"][name]["auc"] <= 1.0
    a = res["agreement"]
    assert -1.0 <= a["spearman_importance"] <= 1.0
    assert 0.0 <= a["local_top3_overlap"] <= 1.0