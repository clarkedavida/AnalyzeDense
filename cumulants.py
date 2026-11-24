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
from functools import lru_cache

import numpy as np

import latqcdtools.base.logger as logger
from latqcdtools.statistics.jackknife import jackknife
from latqcdtools.physics.lattice_params import latticeParams

from paramfile import read_params, add_param_argument

HERE = os.path.dirname(os.path.abspath(__file__))
FORMULADIR = os.path.join(HERE, "formulas")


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


def eval_with(formula: str, values: dict) -> np.ndarray:
    """Evaluate a formula string in the names of values."""
    return np.asarray(eval(formula, {"__builtins__": {}}, dict(values, np=np)), dtype=np.float64)


@lru_cache
def temperature(beta: float, Ns: int, Nt: int) -> float:
    """Temperature in MeV, using the HotQCD f_K scale."""
    return latticeParams(Ns, Nt, beta, scaleType='fk').getT()


def output_results(name: str, mean: float, err: float, beta: float, *, flucdir: str, Ns: int, Nt: int) -> None:
    os.makedirs(flucdir, exist_ok=True)
    with open(os.path.join(flucdir, f"{name}_Ns{Ns}Nt{Nt}.txt"), "a") as fh:
        fh.write("{:0.3f} {:0.8e} {:0.8e} {:0.6f}\n".format(temperature(beta, Ns, Nt), mean, err, beta))


def all_observables(means: dict[str, float], *, NcNf: float, Nt: int, params: dict,
                    uds_formulas: dict, bqs_formulas: dict, composite_formulas: dict) -> dict[str, float]:
    """
    Every output observable from one set of A-means:
      uds cumulants (formulas in the A means), scaled to physical units;
      BQS cumulants (linear combinations of the unscaled uds cumulants), scaled;
      composites (ratios etc.) of the BQS cumulants.
    """
    Z = {k: eval_with(f, dict(means, **params)) for k, f in uds_formulas.items()}
    X = {k: determine_scaling_factor(k, NcNf, Nt) * eval_with(f, Z) for k, f in bqs_formulas.items()}
    C = {k: eval_with(f, X) for k, f in composite_formulas.items()}
    return {**{k: determine_scaling_factor(k, NcNf, Nt) * v for k, v in Z.items()}, **X, **C}


def compute_cumulants(A: dict[str, np.ndarray], *, beta: float, Ns: int, Nt: int, NfNc: float,
                      nblocks: int, flucdir: str, uds_formulas: dict, bqs_formulas: dict, composite_formulas: dict) -> None:
    """
    Jackknife every observable of all_observables. Each jackknife sample evaluates the whole chain
    (uds -> BQS -> composites) on the A-means with one block left out. nblocks == 1 means delete-1.
    The central value is the mean of the jackknife samples (no bias correction).
    """
    NcNf = NfNc
    params = {"NcNf": float(NcNf), "V4": float(Ns**3 * Nt)}
    names = list(A)
    data = np.array([A[n] for n in names])          # (observable, config)
    kw = dict(NcNf=NcNf, Nt=Nt, params=params, uds_formulas=uds_formulas,
              bqs_formulas=bqs_formulas, composite_formulas=composite_formulas)
    keys = list(uds_formulas) + list(bqs_formulas) + list(composite_formulas)

    def f(d):
        obs = all_observables(dict(zip(names, d.mean(axis=1))), **kw)
        return np.array([float(obs[k]) for k in keys])

    numb_blocks = data.shape[1] if nblocks == 1 else nblocks
    mean, err = jackknife(f, data, numb_blocks=numb_blocks, conf_axis=1, biasCorrect=False)
    for k, m, e in zip(keys, mean, err):
        output_results(k, float(m), float(e), beta, flucdir=flucdir, Ns=Ns, Nt=Nt)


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
    logger.info(f"parameters from {args.param}: beta={beta} Ns={Ns} Nt={Nt} Nc={par['Nc']} rooting={par['rooting']}")

    if args.nblocks < 1:
        raise ValueError("--nblocks must be >= 1")

    keys, A = read_table(args.table)
    logger.info(f"beta={beta} -> T={temperature(beta, Ns, Nt):.3f} MeV; {len(keys)} configs from {args.table}")

    if args.nblocks > 1:
        N_adj = (len(keys) // args.nblocks) * args.nblocks
        if N_adj <= 0:
            raise ValueError(f"nblocks={args.nblocks} too large for N={len(keys)}")
        if N_adj != len(keys):
            logger.info(f"Trimming samples for equal blocks: {len(keys)} -> {N_adj} (nblocks={args.nblocks})")
            A = {k: v[:N_adj] for k, v in A.items()}

    formulas = {}
    for name in ("uds_formulas", "bqs_formulas", "formulas"):
        with open(getattr(args, name)) as fh:
            formulas[name] = json.load(fh)

    compute_cumulants(A, beta=beta, Ns=Ns, Nt=Nt, NfNc=par["NfNc"], nblocks=args.nblocks, flucdir=args.flucdir,
                      uds_formulas=formulas["uds_formulas"], bqs_formulas=formulas["bqs_formulas"],
                      composite_formulas=formulas["formulas"])
    logger.info("Done.")


if __name__ == "__main__":
    main()
