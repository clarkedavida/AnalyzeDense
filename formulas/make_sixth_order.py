#!/usr/bin/env python3
#
# make_sixth_order.py
#
# D. Clarke
#
# Generates the sixth-order formulas at mu=0 (needs sympy; only this script does):
#   - formulas/formula6.txt: the linear-mu A-observables AL<ijk> (i+j+k = 2, 4, 6) in terms
#     of linear-mu D-composites DL_..., which make_table.py computes;
#   - the X_uds_<ijk> (i+j+k = 6) entries of formulasXuds.json, in terms of the AL<ijk>;
#   - the X_BQS_<ijk> (i+j+k = 6) entries of formulasXBQS.json, in terms of the X_uds.
# Entries already in the JSON files are kept; sixth-order ones are replaced. The script also
# checks that the second- and fourth-order entries in the JSON files agree with the same
# derivation, and stops if they do not.
#
# Sixth-order cumulants are computed in the linear-mu formulation, as in HotQCD,
# PRD 95, 054504 (2017): M(mu) = M + mu M', so d^n M/dmu^n = 0 for n >= 2 and
#   D_n = (-1)^(n+1) (n-1)! tr[(M^-1 M')^n] (times the rooting factor).
# This is what the measured traces r1, r11, ..., r111111 allow. Every D_n inside a
# sixth-order cumulant, including those of lower-order moments, is taken in this
# formulation, so that the cumulant is that of one well-defined partition function.
# The formulas themselves are derived in derivations/fourthOrderCumulants.pdf.
#
# Usage, from AnalyzeDense/:
#   python3 formulas/make_sixth_order.py
#

import os
import json
import math
from collections import Counter, OrderedDict

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
MAXORDER = 6
FLAVORS = "uds"


def multi_indices(order: int) -> list[tuple[int, int, int]]:
    """All (i, j, k) with i + j + k = order, in the order 006, 015, ..., 600."""
    return [(i, j, order - i - j) for i in range(order + 1) for j in range(order + 1 - i)]


def label(t) -> str:
    return "%d%d%d" % tuple(t)


# =============================================================================
# Moments in terms of D's: a^f_n is the complete Bell polynomial in D^f_1..D^f_n
# =============================================================================
def bell_terms(n: int) -> dict[tuple, int]:
    """
    a_n = sum over partitions of n of (coefficient) prod D_part, as {sorted parts: coefficient}.
    """
    if n == 0:
        return {(): 1}
    t = sp.Symbol("t")
    D = sp.symbols("D1:%d" % (n + 1))
    gen = sp.exp(sum(D[m - 1] * t**m / math.factorial(m) for m in range(1, n + 1)))
    coeff = sp.expand(sp.series(gen, t, 0, n + 1).removeO().coeff(t, n) * math.factorial(n))
    terms = {}
    for monom, c in sp.Poly(coeff, *D).terms():
        parts = []
        for m, power in enumerate(monom, start=1):
            parts += [m] * power
        terms[tuple(sorted(parts))] = int(c)
    return terms


def dl_name(factors: Counter) -> str:
    """
    Name of a linear-mu D-composite: DL_<n><f><power>_..., e.g. DL_1l2_2s for D1l^2 D2s.
    u and d are both 'l': on each configuration D^u_n = D^d_n.
    """
    def order(key):
        n, f = key
        return (f, n)
    parts = []
    for n, f in sorted(factors, key=order):
        p = factors[(n, f)]
        if p == 1:
            parts.append(f"{n}{f}")
        else:
            parts.append(f"{n}{f}{p}")
    return "DL_" + "_".join(parts)


def moment_in_D(t) -> dict[str, int]:
    """A_ijk = <a^u_i a^d_j a^s_k> as {DL name: coefficient}."""
    out = Counter()
    for pu, cu in bell_terms(t[0]).items():
        for pd, cd in bell_terms(t[1]).items():
            for ps, cs in bell_terms(t[2]).items():
                factors = Counter()
                for n in pu + pd:
                    factors[(n, "l")] += 1
                for n in ps:
                    factors[(n, "s")] += 1
                out[dl_name(factors)] += cu * cd * cs
    return dict(out)


# =============================================================================
# Cumulants in terms of moments: X = coefficients of ln(1 + sum A t^i/i!)
# =============================================================================
def cumulants_in_A(maxorder: int, prefix: str) -> dict[tuple, sp.Expr]:
    """
    X_ijk for even i+j+k <= maxorder at mu=0 (odd moments vanish), in symbols <prefix><ijk>.
    """
    idx = [t for n in range(2, maxorder + 1, 2) for t in multi_indices(n)]
    A = {t: sp.Symbol(prefix + label(t)) for t in idx}
    x = {t: A[t] / (math.factorial(t[0]) * math.factorial(t[1]) * math.factorial(t[2])) for t in idx}

    def mul(p, q):
        r = {}
        for a, ca in p.items():
            for b, cb in q.items():
                e = (a[0] + b[0], a[1] + b[1], a[2] + b[2])
                if sum(e) <= maxorder:
                    r[e] = r.get(e, 0) + ca * cb
        return r

    L, xk = {}, {(0, 0, 0): 1}
    for k in range(1, maxorder // 2 + 1):
        xk = mul(xk, x)
        for e, c in xk.items():
            L[e] = L.get(e, 0) + sp.Rational((-1)**(k + 1), k) * c
    return {t: sp.expand(L[t] * math.factorial(t[0]) * math.factorial(t[1]) * math.factorial(t[2]))
            for t in idx}


def with_volume_factors(expr: sp.Expr) -> sp.Expr:
    """
    The A in the table are the moments divided by V = V4*NcNf, so a product of m of them
    gets (V4*NcNf)^(m-1).
    """
    W = sp.Symbol("W")
    out = 0
    for term in sp.Add.make_args(expr):
        c, m = term.as_coeff_Mul()
        nfac = sum(sp.Poly(m).degree_list())
        out += c * W**(nfac - 1) * m
    return out


def code_string(expr: sp.Expr) -> str:
    """A formula as in the JSON files, e.g. -3*(V4*NcNf)*A002**2 + A004."""
    W = sp.Symbol("W")
    terms = []

    def sort_key(term):
        return (-sp.Poly(term.as_coeff_Mul()[1].subs(W, 1)).total_degree(), str(term))

    for term in sorted(sp.Add.make_args(expr), key=sort_key):
        c, m = term.as_coeff_Mul()
        powW = sp.degree(m, W)
        m = m.subs(W, 1)
        factors = []
        if abs(c) != 1:
            factors.append(str(abs(c)))
        if powW == 1:
            factors.append("(V4*NcNf)")
        elif powW > 1:
            factors.append(f"(V4*NcNf)**{powW}")
        factors.append(str(m))
        if c < 0:
            sign = "-"
        else:
            sign = "+"
        terms.append((sign, "*".join(factors)))
    s = terms[0][1]
    if terms[0][0] == "-":
        s = "-" + s
    for sign, body in terms[1:]:
        s += f" {sign} {body}"
    return s


# =============================================================================
# BQS in terms of uds: mu_u = B/3 + 2Q/3, mu_d = B/3 - Q/3, mu_s = B/3 - Q/3 - S
# =============================================================================
def bqs_in_uds(t) -> dict[tuple, sp.Rational]:
    """chi^BQS_t = sum c * chi^uds_m as {m: c}."""
    B, Q, S = sp.symbols("B Q S")
    mu = [B / 3 + 2 * Q / 3, B / 3 - Q / 3, B / 3 - Q / 3 - S]
    c = sp.symbols("cu cd cs")
    expr = 1
    for X, n in zip((B, Q, S), t):
        expr *= sum(sp.diff(m, X) * ci for m, ci in zip(mu, c))**n
    P = sp.Poly(sp.expand(expr), *c)
    return {m: sp.Rational(v) for m, v in P.terms()}


def bqs_string(coeffs: dict) -> str:
    def sort_key(item):
        return [-v for v in item[0]]
    parts = []
    for m, v in sorted(coeffs.items(), key=sort_key):
        if v < 0:
            sign = "-"
        else:
            sign = "+"
        parts.append((sign, f"{abs(v)}*X_uds_{label(m)}"))
    s = parts[0][1]
    if parts[0][0] == "-":
        s = "- " + s
    for sign, body in parts[1:]:
        s += f" {sign} {body}"
    return s


# =============================================================================
# Checks of the existing entries, and output
# =============================================================================
def check_existing(uds: dict, bqs: dict) -> None:
    """The second- and fourth-order entries must agree with this derivation."""
    X = cumulants_in_A(4, "A")
    W = sp.Symbol("W")
    loc = {str(s): s for e in X.values() for s in e.free_symbols}
    loc["V4"], loc["NcNf"] = W, 1
    for t, expr in X.items():
        key = f"X_uds_{label(t)}"
        if key not in uds:
            raise SystemExit(f"{key} is missing from formulasXuds.json")
        got = sp.sympify(uds[key], locals=loc)
        if sp.expand(got - with_volume_factors(expr)) != 0:
            raise SystemExit(f"{key} in formulasXuds.json disagrees with the derivation")
        key = f"X_BQS_{label(t)}"
        if key not in bqs:
            raise SystemExit(f"{key} is missing from formulasXBQS.json")
        U = {f"X_uds_{label(m)}": sp.Symbol(f"X_uds_{label(m)}") for m in multi_indices(sum(t))}
        want = sum(c * U[f"X_uds_{label(m)}"] for m, c in bqs_in_uds(t).items())
        if sp.expand(sp.sympify(bqs[key], locals=U) - want) != 0:
            raise SystemExit(f"{key} in formulasXBQS.json disagrees with the derivation")
    print("second- and fourth-order entries of formulasXuds.json and formulasXBQS.json agree")


def write_formula6(path: str) -> None:
    lines = ["# Linear-mu A-observables for the sixth-order cumulants, generated by",
             "# formulas/make_sixth_order.py: do not edit by hand. AL<ijk> = <a^u_i a^d_j a^s_k>",
             "# with every D_n in the linear-mu formulation. DL_<n><f><p>_... is the D-composite",
             "# prod D_n^f^p (f = l for u and d, s for strange), computed by make_table.py."]
    for n in range(2, MAXORDER + 1, 2):
        for t in multi_indices(n):
            terms = moment_in_D(t)
            body = []
            for name in sorted(terms, key=sort_dl_names):
                c = terms[name]
                if c == 1:
                    body.append(name)
                else:
                    body.append(f"{c}*{name}")
            lines.append(f"AL{label(t)}=" + " + ".join(body))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def sort_dl_names(name: str):
    """Sort DL names by number of factors, then alphabetically."""
    return (-name.count("_"), name)


def update_json(path: str, new: dict) -> None:
    with open(path) as fh:
        old = json.load(fh, object_pairs_hook=OrderedDict)
    out = OrderedDict((k, v) for k, v in old.items() if sum(int(d) for d in k[-3:]) != MAXORDER)
    out.update(new)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=4)
        fh.write("\n")
    print(f"wrote {len(new)} sixth-order entries to {path}")


def main():
    uds_path = os.path.join(HERE, "formulasXuds.json")
    bqs_path = os.path.join(HERE, "formulasXBQS.json")
    with open(uds_path) as fh:
        uds = json.load(fh)
    with open(bqs_path) as fh:
        bqs = json.load(fh)
    check_existing(uds, bqs)

    write_formula6(os.path.join(HERE, "formula6.txt"))
    X = cumulants_in_A(MAXORDER, "AL")
    update_json(uds_path, OrderedDict((f"X_uds_{label(t)}", code_string(with_volume_factors(X[t])))
                                      for t in multi_indices(MAXORDER)))
    update_json(bqs_path, OrderedDict((f"X_BQS_{label(t)}", bqs_string(bqs_in_uds(t)))
                                      for t in multi_indices(MAXORDER)))


if __name__ == "__main__":
    main()
