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
# and writes them to one table, one row "name value error" per observable.
# The output file is overwritten. Its header records Ns, Nt, beta, T and nblocks.
#
# Usage:
#   python3 cumulants.py table.txt --param FILE [--out FILE]
#
# The default output file is cumulants_Ns<Ns>Nt<Nt>b<beta>.txt, e.g. cumulants_Ns40Nt8b6260.txt.
# beta, Ns, Nt, Nc, rooting and nblocks come from the parameter file given with
# --param (see paramfile.py).
#

import os
import re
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


def default_output(Ns: int, Nt: int, beta: float) -> str:
    """cumulants_Ns<Ns>Nt<Nt>b<beta>.txt, with beta written as e.g. 6260 for 6.260."""
    return f"cumulants_Ns{Ns}Nt{Nt}b{beta:.3f}".replace(".", "") + ".txt"


def write_cumulants(path: str, results: dict[str, tuple[float, float]], *, Ns: int, Nt: int,
                    beta: float, nblocks: int, nconf: int) -> None:
    """One row "name value error" per observable, after a header with the run labels."""
    with open(path, "w") as fh:
        fh.write(f"# Ns={Ns} Nt={Nt} beta={beta:.6f} T={temperature(beta, Ns, Nt):.3f} "
                 f"nblocks={nblocks} nconf={nconf}\n")
        fh.write("# name value error\n")
        for name, (m, e) in results.items():
            fh.write(f"{name} {m:.8e} {e:.8e}\n")
    logger.info(f"wrote {len(results)} observables -> {path}")


def read_cumulants(path: str) -> tuple[dict, dict[str, tuple[float, float]]]:
    """Read a write_cumulants table → ({Ns, Nt, beta, T, nblocks, nconf}, {name: (value, error)})."""
    with open(path) as fh:
        labels = {}
        for item in fh.readline().lstrip("#").split():
            k, v = item.split("=")
            labels[k] = int(v) if k in ("Ns", "Nt", "nblocks", "nconf") else float(v)
        results = {}
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            name, m, e = line.split()
            results[name] = (float(m), float(e))
    return labels, results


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


IDENTIFIER = re.compile(r'[A-Za-z_]\w*')


def available_formulas(formulas: dict, names) -> tuple[dict, list]:
    """
    The formulas whose every name is in names → (those formulas, names of the others).
    E.g. a table without the linear-mu A-observables AL... has no sixth-order cumulants.
    """
    known = set(names) | {"np", "V4", "NcNf"}
    keep, skip = {}, []
    for k, f in formulas.items():
        if set(IDENTIFIER.findall(f)) <= known:
            keep[k] = f
        else:
            skip.append(k)
    return keep, skip


def compute_cumulants(A: dict[str, np.ndarray], *, Ns: int, Nt: int, NfNc: float, nblocks: int,
                      uds_formulas: dict, bqs_formulas: dict, composite_formulas: dict) -> dict[str, tuple[float, float]]:
    """
    Jackknife every observable of all_observables → {name: (value, error)}. Each jackknife sample evaluates the whole chain
    (uds -> BQS -> composites) on the A-means with one block left out. nblocks == 1 means delete-1.
    The central value is the mean of the jackknife samples (no bias correction).
    """
    NcNf = NfNc
    params = {"NcNf": float(NcNf), "V4": float(Ns**3 * Nt)}
    names = list(A)
    uds_formulas, skip_uds = available_formulas(uds_formulas, names)
    bqs_formulas, skip_bqs = available_formulas(bqs_formulas, uds_formulas)
    composite_formulas, skip_comp = available_formulas(composite_formulas, bqs_formulas)
    skipped = skip_uds + skip_bqs + skip_comp
    if skipped:
        shown = " ".join(skipped[:6])
        if len(skipped) > 6:
            shown += " ..."
        logger.info(f"the table lacks A-observables for {len(skipped)} observables, which are skipped: {shown}")
    data = np.array([A[n] for n in names])          # (observable, config)
    kw = dict(NcNf=NcNf, Nt=Nt, params=params, uds_formulas=uds_formulas,
              bqs_formulas=bqs_formulas, composite_formulas=composite_formulas)
    keys = list(uds_formulas) + list(bqs_formulas) + list(composite_formulas)

    def f(d):
        obs = all_observables(dict(zip(names, d.mean(axis=1))), **kw)
        return np.array([float(obs[k]) for k in keys])

    numb_blocks = data.shape[1] if nblocks == 1 else nblocks
    mean, err = jackknife(f, data, numb_blocks=numb_blocks, conf_axis=1, biasCorrect=False)
    return {k: (float(m), float(e)) for k, m, e in zip(keys, mean, err)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compute cumulants from a make_table.py A-observable table.")
    ap.add_argument("table", help="table written by make_table.py")
    add_param_argument(ap)
    ap.add_argument("--uds-formulas", default=os.path.join(FORMULADIR, "formulasXuds.json"))
    ap.add_argument("--bqs-formulas", default=os.path.join(FORMULADIR, "formulasXBQS.json"))
    ap.add_argument("--formulas", default=os.path.join(FORMULADIR, "formulascomposite.json"),
                    help="composite observables in terms of X_BQS_*")
    ap.add_argument("--out", help="output table (overwritten); default cumulants_Ns<Ns>Nt<Nt>b<beta>.txt")
    args = ap.parse_args(argv)
    par = read_params(args.param)
    beta, Ns, Nt, nblocks = par["beta"], par["Ns"], par["Nt"], par["nblocks"]
    logger.info(f"parameters from {args.param}: beta={beta} Ns={Ns} Nt={Nt} Nc={par['Nc']} "
                f"rooting={par['rooting']} nblocks={nblocks}")

    if nblocks < 1:
        raise ValueError("nblocks must be >= 1")

    keys, A = read_table(args.table)
    logger.info(f"beta={beta} -> T={temperature(beta, Ns, Nt):.3f} MeV; {len(keys)} configs from {args.table}")

    if nblocks > 1:
        N_adj = (len(keys) // nblocks) * nblocks
        if N_adj <= 0:
            raise ValueError(f"nblocks={nblocks} too large for N={len(keys)}")
        if N_adj != len(keys):
            logger.info(f"Trimming samples for equal blocks: {len(keys)} -> {N_adj} (nblocks={nblocks})")
            A = {k: v[:N_adj] for k, v in A.items()}

    formulas = {}
    for name in ("uds_formulas", "bqs_formulas", "formulas"):
        with open(getattr(args, name)) as fh:
            formulas[name] = json.load(fh)

    results = compute_cumulants(A, Ns=Ns, Nt=Nt, NfNc=par["NfNc"], nblocks=nblocks,
                                uds_formulas=formulas["uds_formulas"], bqs_formulas=formulas["bqs_formulas"],
                                composite_formulas=formulas["formulas"])
    write_cumulants(args.out or default_output(Ns, Nt, beta), results, Ns=Ns, Nt=Nt, beta=beta,
                    nblocks=nblocks, nconf=len(next(iter(A.values()))))


if __name__ == "__main__":
    main()
