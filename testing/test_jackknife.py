#
# test_jackknife.py
#
# Checks for jackknife_functions.py against results known in closed form.
#

import numpy as np
import pytest

from jackknife_functions import jackknife_stats, block_jackknife_estimate


def test_jackknife_stats_hand_computed():
    # mean 2.5, sum of squared deviations 5 → sqrt(3/4 * 5)
    m, e = jackknife_stats([1.0, 2.0, 3.0, 4.0])
    assert m == pytest.approx(2.5, rel=1e-15)
    assert e == pytest.approx(np.sqrt(3.75), rel=1e-15)


def test_jackknife_stats_needs_two_samples():
    with pytest.raises(ValueError):
        jackknife_stats([1.0])


def test_delete1_jackknife_of_mean_is_standard_error():
    # For a linear estimator the delete-1 jackknife error equals std/sqrt(N).
    x = np.random.default_rng(7).normal(size=37)
    est, orig, jkmean, _ = block_jackknife_estimate({"x": x}, "x", 1)
    assert len(est) == x.size
    m, e = jackknife_stats(est)
    assert orig == pytest.approx(x.mean(), rel=1e-13)
    assert m == pytest.approx(x.mean(), rel=1e-13)
    assert e == pytest.approx(x.std(ddof=1) / np.sqrt(x.size), rel=1e-12)


def test_block_jackknife_of_mean_is_standard_error_of_block_means():
    # With equal blocks, the block jackknife of a mean equals the standard error
    # computed from the block means.
    x = np.random.default_rng(8).normal(size=60)
    nb = 12
    est, _, _, _ = block_jackknife_estimate({"x": x}, "x", nb)
    assert len(est) == nb
    _, e = jackknife_stats(est)
    bm = x.reshape(nb, -1).mean(axis=1)
    assert e == pytest.approx(bm.std(ddof=1) / np.sqrt(nb), rel=1e-12)


def test_block_jackknife_nonlinear_formula_and_params():
    rng = np.random.default_rng(9)
    data = {"a": rng.normal(1.0, 0.1, size=40), "b": rng.normal(2.0, 0.1, size=40)}
    est, orig, jkmean, var = block_jackknife_estimate(data, "c*a**2/b", 10, c=3.0)
    assert orig == pytest.approx(3.0 * data["a"].mean() ** 2 / data["b"].mean(), rel=1e-13)
    # The returned variance must be consistent with jackknife_stats.
    m, e = jackknife_stats(est)
    assert m == pytest.approx(jkmean, rel=1e-13)
    assert e == pytest.approx(np.sqrt(var), rel=1e-12)
