#
# test_composites.py
#
# build_Dops / compute_composites on fixed synthetic input. Structural checks,
# plus a comparison of every composite against stored reference values.
#

import numpy as np
import pytest

import Dobs_compute_jsonl as dc
import _helpers as H


def test_build_Dops_definitions():
    R = H.synthetic_R()
    D = dc.build_Dops({("s", 1): R})
    k = ("s", 1)
    np.testing.assert_allclose(D["D2uops"][k], R["r2_ll"] - R["r11_ll"], rtol=1e-15)
    np.testing.assert_allclose(D["D3sops"][k],
                               R["r3_ss"] - 3 * R["r12_ss"] + 2 * R["r111_ss"], rtol=1e-15)
    np.testing.assert_allclose(
        D["D4uops"][k],
        R["r4_ll"] - 4 * R["r13_ll"] - 3 * R["r22_ll"] + 12 * R["r112_ll"] - 6 * R["r1111_ll"],
        rtol=1e-15)
    # The three D1 pools
    np.testing.assert_array_equal(D["D1uops_sh"][k], R["r1_ll_sh"])
    np.testing.assert_array_equal(D["D1sops_ind"][k], R["r1_ss_ind"])
    np.testing.assert_array_equal(D["D1uops_all"][k], R["r1_ll"])
    # Isospin: d == u
    assert D["D1dops_all"][k] is D["D1uops_all"][k]
    assert D["D2dops"][k] is D["D2uops"][k]


def test_build_Dops_missing_term_raises():
    R = H.synthetic_R()
    del R["r22_ss"]
    with pytest.raises(KeyError):
        dc.build_Dops({("s", 1): R})


def test_cross_mass_D1_uses_joint_ustat():
    # D11us = -VNfNc * U(D1u, D1s) on the full D1 pool
    R = H.synthetic_R()
    Ns, Nt, NfNc = 8.0, 4.0, 0.75
    VNfNc = Ns**3 * Nt * NfNc
    comps = dc.compute_composites({("s", 1): R}, Ns, Nt, NfNc)
    expected = -VNfNc * dc._u_stat_mix([R["r1_ll"], R["r1_ss"]])
    assert comps["D11us"][("s", 1)] == pytest.approx(expected, rel=1e-13)
    assert comps["D1d2D1s2"][("s", 1)] == pytest.approx(
        VNfNc**3 * dc._u_stat_mix([R["r1_ll"], R["r1_ll"], R["r1_ss"], R["r1_ss"]]), rel=1e-13)


def test_isospin_aliases_equal():
    comps = dc.compute_composites({("s", 1): H.synthetic_R()}, 8.0, 4.0, 0.75)
    for a, b in [("D11us", "D11ds"), ("D1u2", "D1d2"), ("D1dD3u", "D1dD3d")]:
        assert comps[a] == comps[b]


def test_composites_match_reference():
    ref = H.load_json(H.COMPOSITES_REF)
    H.assert_dicts_close(H.synthetic_composites(), ref["values"], rtol=1e-12, atol=0.0)
