import numpy as np

from monitoring.psi import psi


def test_psi_identical_is_zero():
    x = np.random.RandomState(0).normal(size=1000)
    assert psi(x, x) < 1e-6


def test_psi_detects_shift():
    rng = np.random.RandomState(0)
    assert psi(rng.normal(size=1000), rng.normal(2, 1, size=1000)) > 0.25
