#
# test_ustats.py
#
# The unbiased product estimators are checked against their definition: the
# average over all ordered tuples of DISTINCT noise vectors. These tests do not
# depend on stored reference numbers.
#

import itertools

import numpy as np
import pytest

from latqcdtools.base.logger import ToolboxException

import make_table as dc


def brute_force_mix(arrs):
    """Average of a0[i]*a1[j]*... over all ordered tuples of distinct indices."""
    n = len(arrs[0])
    vals = [np.prod([a[i] for a, i in zip(arrs, idx)])
            for idx in itertools.permutations(range(n), len(arrs))]
    return float(np.mean(vals))


@pytest.fixture
def arrays():
    rng = np.random.default_rng(2024)
    return [rng.normal(loc=0.4, size=7) for _ in range(4)]


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_single_power_matches_definition(arrays, k):
    a = arrays[0]
    assert dc._u_stat_single_power(a, k) == pytest.approx(brute_force_mix([a] * k), rel=1e-12)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_mix_matches_definition(arrays, k):
    arrs = arrays[:k]
    assert dc._u_stat_mix(arrs) == pytest.approx(brute_force_mix(arrs), rel=1e-12)


@pytest.mark.parametrize("pattern", [(0, 0, 1), (0, 1, 1, 1), (0, 0, 1, 1), (0, 0, 0, 1)])
def test_mix_with_repeated_arrays(arrays, pattern):
    # e.g. uprod(D1u, D1u, D1s, D1s) as used in compute_composites
    arrs = [arrays[i] for i in pattern]
    assert dc._u_stat_mix(arrs) == pytest.approx(brute_force_mix(arrs), rel=1e-12)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_mix_of_identical_arrays_equals_single_power(arrays, k):
    a = arrays[0]
    assert dc._u_stat_mix([a] * k) == pytest.approx(dc._u_stat_single_power(a, k), rel=1e-12)


def test_mix_rejects_unequal_lengths():
    with pytest.raises(ToolboxException):
        dc._u_stat_mix([np.ones(5), np.ones(6)])


def test_too_few_samples_give_nan():
    assert np.isnan(dc._u_stat_single_power(np.ones(3), 4))
    assert np.isnan(dc._u_stat_mix([np.ones(2)] * 3))


def test_ObsunbProduct_on_dicts(arrays):
    d1 = {("s", 1): arrays[0], ("s", 2): arrays[1]}
    d2 = {("s", 1): arrays[2], ("s", 2): arrays[3]}
    out = dc.ObsunbProduct((d1, d2))
    for key in d1:
        assert out[key] == pytest.approx(brute_force_mix([d1[key], d2[key]]), rel=1e-12)
    out2 = dc.ObsunbProduct((d1,), 3)
    for key in d1:
        assert out2[key] == pytest.approx(brute_force_mix([d1[key]] * 3), rel=1e-12)
