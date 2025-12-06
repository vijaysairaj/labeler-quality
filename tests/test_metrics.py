import numpy as np
from labeler_quality.metrics.agreement import cohens_kappa, fleiss_kappa
from labeler_quality.metrics.bias import bias_score, chi_square_test


def test_cohens_kappa():
    a = np.array([0, 1, 1, 0])
    b = np.array([0, 1, 0, 0])
    k = cohens_kappa(a, b)
    assert -1.0 <= k <= 1.0


def test_fleiss_kappa():
    mat = np.array([[0, 0, 1], [1, 1, -1], [0, 1, 1]])
    k = fleiss_kappa(mat)
    assert -1.0 <= k <= 1.0


def test_bias_metrics():
    al = [1, 1, 0, 1]
    gl = [1, 0, 0, 1, 1]
    bs = bias_score(al, gl)
    assert 0.0 <= bs <= 1.0
    chi2, p = chi_square_test([1, 1, 0], [0, 1, 1])
    assert chi2 >= 0
