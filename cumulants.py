#!/usr/bin/env python3
#
# cumulants.py
#
# J. Goswami, D. Clarke
#
# Step 2 of the analysis. Reads the A-observable table written by make_table.py
# and computes, with a (block) jackknife,
#   - the uds cumulants       X_uds_*  (formulas/formulasXuds.json)
#   - the BQS cumulants       X_BQS_*  (formulas/formulasXBQS.json)
#   - composite observables   R_*, DIF_* (formulas/formulascomposite.json)
# Each result is appended as one line "T mean err beta" to
# <flucdir>/<name>_Ns<Ns>Nt<Nt>.txt.
#
# Usage:
#   python3 cumulants.py table.txt --nblocks 20 [--param FILE]
#
# beta, Ns, Nt, Nc and rooting come from AnalyzeDense.param, or from the file given
# with --param (see paramfile.py).
#

import os
import json
import argparse

import numpy as np

from paramfile import read_params, add_param_argument

HERE = os.path.dirname(os.path.abspath(__file__))
FORMULADIR = os.path.join(HERE, "formulas")

temperature_map = {
    6.260 : 136.98,
    6.935 : 135.8,
    6.973 : 140.86,
    7.010 : 145.95,
    7.054 : 152.19,
    7.095 : 158.21,
    7.130 : 163.5,
    7.156 : 167.53,
    7.188 : 172.6,
    7.220 : 177.8,
}


# =============================================================================
# Jackknife
# =============================================================================
def jackknife_stats(pseudo_values):
    """Jackknife mean and standard error from delete-one/delete-block estimates."""
    pseudo_values = np.asarray(pseudo_values, dtype=float)
    N = len(pseudo_values)
    if N <= 1:
        raise ValueError("Need at least two jackknife samples.")
    jackknife_mean = np.mean(pseudo_values)
    diffs = pseudo_values - jackknife_mean
    jackknife_se = np.sqrt((N - 1) / N * np.sum(diffs**2))
    return jackknife_mean, jackknife_se


def block_jackknife_estimate(data, formula, num_blocks, **params):
    """
    Evaluate formula (a string in the names of data and params) on the means of
    data with one block left out at a time. num_blocks == 1 means delete-1.
    Returns (estimates, original estimate, jackknife mean, jackknife variance).
    """
    N = len(next(iter(data.values())))
    original_context = {name: np.mean(values) for name, values in data.items()}
    original_context.update(params)
    original_estimate = eval(formula, {}, original_context)

    if num_blocks == 1:
        slices = [i for i in range(N)]
    else:
        block_size = int(np.ceil(N / num_blocks))
        slices = [np.s_[b*block_size:min(b*block_size + block_size, N)] for b in range(num_blocks)]

    estimates = []
    for sl in slices:
        context = {name: np.mean(np.delete(values, sl)) for name, values in data.items()}
        context.update(params)
        estimates.append(eval(formula, {}, context))

    jackknife_mean = np.mean(estimates)
    jackknife_variance = (len(estimates) - 1) * np.sum((np.array(estimates) - jackknife_mean) ** 2) / len(estimates)
    return np.array(estimates), original_estimate, jackknife_mean, jackknife_variance


# =============================================================================
# Pipeline
# =============================================================================
def determine_scaling_factor(variable_name: str, NcNf: float, Nt: int) -> float:
    """
    Factor in front of a cumulant to express it in physical units, from the sum of
    the digits in its name. See hep-lat/0501030 eq (A.33).
      2 -> NcNf * Nt^2,  4 -> NcNf,  6 -> NcNf / Nt^2,  else -> 1
    """
    digit_sum = sum(int(d) for d in variable_name if d.isdigit())
    if digit_sum == 2:
        return NcNf * (Nt**2)
    elif digit_sum == 4:
        return NcNf
    elif digit_sum == 6:
        return NcNf / (Nt**2)
    return 1


def read_table(path: str) -> tuple[list[tuple[str, int]], dict[str, np.ndarray]]:
    """Read a make_table.py table → (keys, {A-name: array over configs})."""
    with open(path) as fh:
        header = fh.readline()
        if not header.startswith("#"):
            raise ValueError(f"{path}: first line must be the '# stream config A...' header")
        names = header[1:].split()
        if names[:2] != ["stream", "config"]:
            raise ValueError(f"{path}: header must start with 'stream config'")
        keys, rows = [], []
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if len(parts) != len(names):
                raise ValueError(f"{path}: row has {len(parts)} columns, header has {len(names)}")
            keys.append((parts[0], int(parts[1])))
            rows.append([float(x) for x in parts[2:]])
    arr = np.array(rows, dtype=np.float64)
    return keys, {n: arr[:, j] for j, n in enumerate(names[2:])}


def eval_with(formula: str, values: dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate a formula string on jackknife arrays."""
    return np.asarray(eval(formula, {"__builtins__": {}}, dict(values, np=np)), dtype=np.float64)


def output_results(name: str, mean: float, err: float, beta: float, *, flucdir: str, Ns: int, Nt: int) -> None:
    os.makedirs(flucdir, exist_ok=True)
    with open(os.path.join(flucdir, f"{name}_Ns{Ns}Nt{Nt}.txt"), "a") as fh:
        fh.write("{:0.3f} {:0.8e} {:0.8e} {:0.6f}\n".format(temperature_map[beta], mean, err, beta))


def compute_cumulants(A: dict[str, np.ndarray], *, beta: float, Ns: int, Nt: int, NfNc: float,
                      nblocks: int, flucdir: str, uds_formulas: dict, bqs_formulas: dict, composite_formulas: dict) -> None:
    NcNf = NfNc
    params = {"NcNf": float(NcNf), "V4": float(Ns**3 * Nt)}

    # uds cumulants: jackknife of formulas in the A means
    Z = {}
    for key, formula in uds_formulas.items():
        Z[key], _, _, _ = block_jackknife_estimate(A, formula, nblocks, **params)
        m, e = jackknife_stats(Z[key])
        s = determine_scaling_factor(key, NcNf, Nt)
        output_results(key, float(s*m), float(s*e), beta, flucdir=flucdir, Ns=Ns, Nt=Nt)

    # BQS cumulants: linear combinations of the uds jackknife samples
    X = {}
    for key, formula in bqs_formulas.items():
        X[key] = determine_scaling_factor(key, NcNf, Nt) * eval_with(formula, Z)
        m, e = jackknife_stats(X[key])
        output_results(key, float(m), float(e), beta, flucdir=flucdir, Ns=Ns, Nt=Nt)

    # composites (ratios etc.) of the BQS jackknife samples
    for key, formula in composite_formulas.items():
        m, e = jackknife_stats(eval_with(formula, X))
        output_results(key, float(m), float(e), beta, flucdir=flucdir, Ns=Ns, Nt=Nt)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compute cumulants from a make_table.py A-observable table.")
    ap.add_argument("table", help="table written by make_table.py")
    add_param_argument(ap)
    ap.add_argument("--nblocks", type=int, default=1,
                    help="jackknife blocks; 1 = delete-1. N is trimmed to a multiple of nblocks.")
    ap.add_argument("--uds-formulas", default=os.path.join(FORMULADIR, "formulasXuds.json"))
    ap.add_argument("--bqs-formulas", default=os.path.join(FORMULADIR, "formulasXBQS.json"))
    ap.add_argument("--formulas", default=os.path.join(FORMULADIR, "formulascomposite.json"),
                    help="composite observables in terms of X_BQS_*")
    ap.add_argument("--flucdir", default="flucdata", help="output directory (files are appended to)")
    args = ap.parse_args(argv)
    par = read_params(args.param)
    beta, Ns, Nt = par["beta"], par["Ns"], par["Nt"]
    print(f"[INFO] parameters from {args.param}: beta={beta} Ns={Ns} Nt={Nt} Nc={par['Nc']} rooting={par['rooting']}")

    if beta not in temperature_map:
        raise ValueError(f"No temperature mapping for beta={beta}. Extend temperature_map.")
    if args.nblocks < 1:
        raise ValueError("--nblocks must be >= 1")

    keys, A = read_table(args.table)
    print(f"[INFO] beta={beta} -> T={temperature_map[beta]:.3f}; {len(keys)} configs from {args.table}")

    if args.nblocks > 1:
        N_adj = (len(keys) // args.nblocks) * args.nblocks
        if N_adj <= 0:
            raise ValueError(f"nblocks={args.nblocks} too large for N={len(keys)}")
        if N_adj != len(keys):
            print(f"[INFO] Trimming samples for equal blocks: {len(keys)} -> {N_adj} (nblocks={args.nblocks})")
            A = {k: v[:N_adj] for k, v in A.items()}

    formulas = {}
    for name in ("uds_formulas", "bqs_formulas", "formulas"):
        with open(getattr(args, name)) as fh:
            formulas[name] = json.load(fh)

    compute_cumulants(A, beta=beta, Ns=Ns, Nt=Nt, NfNc=par["NfNc"], nblocks=args.nblocks, flucdir=args.flucdir,
                      uds_formulas=formulas["uds_formulas"], bqs_formulas=formulas["bqs_formulas"],
                      composite_formulas=formulas["formulas"])
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
