#
# test_sixth_order.py
#
# Checks of the sixth-order (linear-mu) cumulants that do not use the moment-cumulant
# formulas themselves:
#   - the general unbiased U-statistic against a brute-force average over distinct vectors;
#   - the whole chain linear_composites -> formula6.txt -> formulasXuds.json -> formulasXBQS.json
#     on a synthetic ensemble whose D_n are known exactly. In the linear-mu formulation
#     ln det M_f(mu) = ln det M_f + sum_n D^f_n mu^n / n! exactly (to the order kept), so
#     Z(mu)/Z(0) = < exp(sum_f sum_n D^f_n mu_f^n / n!) > and every cumulant is a Taylor
#     coefficient of its logarithm, computed here with truncated power series.
#

import os
import json
import math
import itertools

import numpy as np
import pytest

import _helpers as H
import make_table as mt
import cumulants as cu

ORDER = 6
SHAPE = (ORDER + 1,) * 3


# ---------------------------------------------------------------------------
# U-statistics
# ---------------------------------------------------------------------------
def brute_force(arrs):
    """Average of a0[i0] a1[i1] ... over all tuples of distinct indices."""
    n = len(arrs[0])
    total, count = 0.0, 0
    for idx in itertools.permutations(range(n), len(arrs)):
        prod = 1.0
        for a, i in zip(arrs, idx):
            prod *= a[i]
        total += prod
        count += 1
    return total / count


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_general_ustat_matches_brute_force(k):
    rng = np.random.default_rng(k)
    base = [rng.normal(size=8) for _ in range(3)]
    arrs = [base[j % 3] for j in range(k)]          # repeated arrays, as for powers
    assert mt._u_stat_general(arrs) == pytest.approx(brute_force(arrs), rel=1e-10)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_general_ustat_matches_mix(k):
    rng = np.random.default_rng(10 + k)
    arrs = [rng.normal(size=30) for _ in range(k)]
    assert mt._u_stat_general(arrs) == pytest.approx(mt._u_stat_mix(arrs), rel=1e-12)


# ---------------------------------------------------------------------------
# Truncated power series in three variables, as arrays c[i, j, k] of coefficients
# ---------------------------------------------------------------------------
DEGREE = np.add.outer(np.add.outer(np.arange(ORDER + 1), np.arange(ORDER + 1)), np.arange(ORDER + 1))


def series_mul(a, b):
    out = np.zeros(SHAPE, dtype=complex)
    for i, j, k in zip(*np.nonzero(a)):
        shifted = np.zeros(SHAPE, dtype=complex)
        shifted[i:, j:, k:] = b[:ORDER + 1 - i, :ORDER + 1 - j, :ORDER + 1 - k]
        out += a[i, j, k] * shifted
    out[DEGREE > ORDER] = 0
    return out


def series_one():
    one = np.zeros(SHAPE, dtype=complex)
    one[0, 0, 0] = 1
    return one


def series_exp(s):
    """exp(s) for s without constant term."""
    out, term = series_one(), series_one()
    for k in range(1, ORDER + 1):
        term = series_mul(term, s) / k
        out = out + term
    return out


def series_log1p(y):
    """log(1 + y) for y without constant term."""
    out, power = np.zeros(SHAPE, dtype=complex), series_one()
    for k in range(1, ORDER + 1):
        power = series_mul(power, y)
        out = out + (-1)**(k + 1) * power / k
    return out


def linear_form(cB, cQ, cS):
    """cB*x + cQ*y + cS*z as a series."""
    s = np.zeros(SHAPE, dtype=complex)
    s[1, 0, 0], s[0, 1, 0], s[0, 0, 1] = cB, cQ, cS
    return s


# ---------------------------------------------------------------------------
# Synthetic C-symmetric ensemble with constant noise vectors
# ---------------------------------------------------------------------------
V = 0.75 * 4**3 * 2          # V4 * NcNf for Ns = 4, Nt = 2, NcNf = 0.75
NS, NT, NCNF = 4, 2, 0.75
BASES = {n: base for n, (_, base) in mt.LINEAR_D.items()}


def ensemble(seed=3, nconf=4, nvec=7):
    """
    Per-config R (every noise vector gives the same, exact value) for nconf configs and
    their charge conjugates (odd traces flipped), so that odd moments vanish as at mu=0.
    Returns [(R, {flavor: [D_1..D_6]})] with the D_n as complex numbers (times V).
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nconf):
        t = {tag: rng.normal(scale=0.25, size=ORDER) / V for tag in ("ll", "ss")}
        for sign in (1, -1):
            R, D = {}, {}
            for tag, f in (("ll", "l"), ("ss", "s")):
                Dn = []
                for n in range(1, ORDER + 1):
                    val = t[tag][n - 1] * sign**n
                    R[f"{BASES[n]}_{tag}"] = np.full(nvec, val)
                    # ln det(M + mu M') = ln det M + sum_n (-1)^(n+1) mu^n/n tr[(M^-1 M')^n]
                    c = (-1)**(n + 1) * math.factorial(n - 1)
                    if n % 2:
                        Dn.append(1j * c * V * val)       # odd traces are imaginary
                    else:
                        Dn.append(c * V * val)
                D[f] = Dn
            out.append((R, D))
    return out


def lnZ_series(confs, mu_forms):
    """ln <exp(sum_f sum_n D^f_n mu_f^n / n!)> with mu_f given as series, for f = u, d, s."""
    total = np.zeros(SHAPE, dtype=complex)
    for _, D in confs:
        s = np.zeros(SHAPE, dtype=complex)
        for f, mu in zip(("l", "l", "s"), mu_forms):
            power = series_one()
            for n in range(1, ORDER + 1):
                power = series_mul(power, mu)
                s = s + D[f][n - 1] * power / math.factorial(n)
        total = total + series_exp(s)
    return series_log1p(total / len(confs) - series_one())


def taylor(series, t):
    return series[t] * math.factorial(t[0]) * math.factorial(t[1]) * math.factorial(t[2])


def code_cumulants(confs):
    """uds (unscaled) and BQS (unscaled) cumulants as the code computes them, times V."""
    rows = []
    for i, (R, _) in enumerate(confs):
        rows.append(("s", i, mt.linear_composites(R, V)))
    A = mt.densecode_A(rows, mt.read_formula_txt(mt.A6_FORMULAS))
    means = {k: float(np.mean(v)) for k, v in A.items()}
    uds = H.load_json(os.path.join(H.CODEDIR, "formulas", "formulasXuds.json"))
    bqs = H.load_json(os.path.join(H.CODEDIR, "formulas", "formulasXBQS.json"))
    six = [k for k in uds if sum(int(d) for d in k[-3:]) == ORDER]
    params = {"V4": float(NS**3 * NT), "NcNf": NCNF}
    Z = {k: float(cu.eval_with(uds[k], dict(means, **params))) for k in six}
    X = {k: float(cu.eval_with(bqs[k], Z)) for k in bqs if k[-3:] in {s[-3:] for s in six}}
    return {k: V * v for k, v in Z.items()}, {k: V * v for k, v in X.items()}


def indices():
    return [(i, j, ORDER - i - j) for i in range(ORDER + 1) for j in range(ORDER + 1 - i)]


def test_formula6_columns():
    confs = ensemble()
    rows = [("s", i, mt.linear_composites(R, V)) for i, (R, _) in enumerate(confs)]
    A = mt.densecode_A(rows, mt.read_formula_txt(mt.A6_FORMULAS))
    assert set(A) == {f"AL{i}{j}{k}" for n in (2, 4, 6) for i in range(n + 1)
                      for j in range(n + 1 - i) for k in [n - i - j]}


def test_uds_sixth_order_from_lnZ():
    confs = ensemble()
    Z, _ = code_cumulants(confs)
    x = linear_form(1, 0, 0)
    y = linear_form(0, 1, 0)
    z = linear_form(0, 0, 1)
    lnZ = lnZ_series(confs, (x, y, z))
    for t in indices():
        want = taylor(lnZ, t)
        assert abs(want.imag) < 1e-9 * max(1.0, abs(want.real))
        got = Z["X_uds_%d%d%d" % t]
        assert got == pytest.approx(want.real, rel=1e-8, abs=1e-10), t


def test_bqs_sixth_order_from_lnZ():
    confs = ensemble(seed=5)
    _, X = code_cumulants(confs)
    mu_u = linear_form(1/3, 2/3, 0)
    mu_d = linear_form(1/3, -1/3, 0)
    mu_s = linear_form(1/3, -1/3, -1)
    lnZ = lnZ_series(confs, (mu_u, mu_d, mu_s))
    for t in indices():
        want = taylor(lnZ, t).real
        got = X["X_BQS_%d%d%d" % t]
        assert got == pytest.approx(want, rel=1e-8, abs=1e-10), t


def test_missing_sixth_order_traces_give_nan():
    R = H.synthetic_R()
    del R["r11111_ll"]
    vals = mt.linear_composites(R, V)
    assert all(np.isnan(v) for v in vals.values())


def test_table_without_sixth_order_skips_those_cumulants():
    uds = H.load_json(os.path.join(H.CODEDIR, "formulas", "formulasXuds.json"))
    names = [f"A{k[-3:]}" for k in uds if sum(int(d) for d in k[-3:]) < ORDER]
    keep, skip = cu.available_formulas(uds, names)
    assert all(sum(int(d) for d in k[-3:]) < ORDER for k in keep)
    assert len(skip) == 28


def test_drop_unmeasured():
    A = {"A200": np.ones(3), "AL200": np.full(3, np.nan), "AL600": np.full(3, np.nan)}
    assert set(mt.drop_unmeasured(A)) == {"A200"}
    A["AL200"][0] = 1.0
    A["AL600"][0] = 1.0
    assert set(mt.drop_unmeasured(A)) == {"A200", "AL200", "AL600"}
