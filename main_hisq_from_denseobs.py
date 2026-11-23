# 
# main_hisq_from_denseobs.py                                                               
# 
# J. Goswami 
# 

import os,pickle,argparse
from collections import OrderedDict
import numpy as np
from jackknife_functions import jackknife_stats, block_jackknife_estimate

from DenseObs import uds_formulas, bqs_formulas, Aformulas, Nc, Nf
import latqcdtools.base.logger as logger
from latqcdtools.interfaces.interfaces import readJSON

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

# ----------------------------
# Helpers
# ----------------------------
def determine_scaling_factor(variable_name: str, NcNf: int, Nt: int) -> int:
    """
    Factor in front of final cumulant to express it in physical units. See hep-lat/0501030 eq (A.33). 
      digit_sum==2 -> NcNf * Nt^2
      digit_sum==4 -> NcNf
      digit_sum==6 -> NcNf / Nt^2
      else -> 1
    """
    digit_sum = sum(int(d) for d in variable_name if d.isdigit())
    if digit_sum == 2:
        return NcNf * (Nt**2)
    elif digit_sum == 4:
        return NcNf
    elif digit_sum == 6:
        return NcNf / (Nt**2)
    return 1 # Needed for composite observables


def output_results(variable_name: str, mean: float, std_error: float, beta: float, 
                   *, out_flucdir: str, Ns: int, Nt: int) -> None:
    os.makedirs(out_flucdir, exist_ok=True)

    temperature = temperature_map[beta]
    arr = np.array([temperature, mean, std_error, beta], dtype=float)

    res = "{:0.3f} {:0.8e} {:0.8e} {:0.6f}\n".format(arr[0], arr[1], arr[2], arr[3])

    output_file = os.path.join(
        out_flucdir,
        f"{variable_name}_Ns{Ns}Nt{Nt}.txt"
    )
    with open(output_file, "a") as f_out: 
        f_out.write(res)


def load_denseobs_pickle(path: str) -> list[dict]:
    """
    Reads denseObs outpickle:
      payload = {"vars": {"by_stream": by_stream}}
    by_stream[stream][config] = entry dict with D* values etc.
    Returns flat list of entries.
    """
    with open(path, "rb") as fh:
        payload = pickle.load(fh)

    try:
        by_stream = payload["vars"]["by_stream"]
    except Exception as e:
        raise ValueError(f"Input pickle does not look like denseObs output: {e}")

    def stream_sort_key(s: str):
        s = str(s)
        return (0, s) if not s.isdigit() else (1, int(s))

    entries = []
    for stream in sorted(by_stream.keys(), key=stream_sort_key):
        conf_map = by_stream[stream]
        for conf in sorted(conf_map.keys()):
            entry = dict(conf_map[conf])
            entry["stream"] = str(entry.get("stream", stream))
            entry["config"] = int(entry.get("config", conf))
            entries.append(entry)

    if not entries:
        raise ValueError("No (stream,config) entries found in denseObs pickle.")
    return entries


#def entries_to_data_arrays(entries: list[dict]) -> tuple[dict[str, np.ndarray], list[tuple[str, int]]]:
#    keys = [(e["stream"], int(e["config"])) for e in entries]
#
#    meta = {"stream", "config", "Ns", "Nt", "NfNc", "VNfNc"}
#    vars_all = sorted({k for e in entries for k in e.keys() if k not in meta})
#
#    data = {}
#    for v in vars_all:
#        data[v] = np.array([float(e.get(v, np.nan)) for e in entries], dtype=np.float64)
#
#    return data, keys

def entries_to_data_arrays(
    entries: list[dict],
) -> tuple[dict[str, np.ndarray], list[tuple[str, int]]]:
    keys = [(str(e["stream"]), int(e["config"])) for e in entries]

    # Known metadata keys (extend freely, but we also auto-filter below)
    meta = {
        "stream", "config",
        "Ns", "Nt", "NfNc", "VNfNc",
        "schema", "version", "format", "tag", "timestamp",
    }

    def to_float_or_nan(x) -> float:
        """Best-effort numeric coercion; non-numeric -> NaN."""
        if x is None:
            return float("nan")
        if isinstance(x, (int, float, np.number)):
            return float(x)
        if isinstance(x, str):
            s = x.strip()
            if not s:
                return float("nan")
            try:
                return float(s)
            except ValueError:
                return float("nan")
        # dict/list/bytes/etc -> treat as non-numeric
        return float("nan")

    vars_all = sorted({k for e in entries for k in e.keys() if k not in meta})

    data: dict[str, np.ndarray] = {}
    dropped: list[str] = []

    for v in vars_all:
        arr = np.array([to_float_or_nan(e.get(v, None)) for e in entries], dtype=np.float64)

        # If a variable is *entirely* non-numeric, drop it (likely metadata like DOBS_JSONL_v1_...)
        if np.all(np.isnan(arr)):
            dropped.append(v)
            continue

        data[v] = arr

    if dropped:
        preview = ", ".join(dropped[:12])
        suffix = " ..." if len(dropped) > 12 else ""
        print(f"[INFO] Dropped {len(dropped)} non-numeric variables: {preview}{suffix}")

    return data, keys


def read_formula_txt(path: str) -> OrderedDict:
    """
    Parse formula.txt with lines:
      A002=D1s2 + D2s
    """
    formulas = OrderedDict() # May have to do with how organized in pkl file? Doesn't have to be pkl? 
    with open(path, "r") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "#" in line:
                line = line.split("#", 1)[0].strip()
            if "=" not in line:
                continue
            k, expr = line.split("=", 1)
            k = k.strip()
            expr = expr.strip()
            if k:
                formulas[k] = expr
    if not formulas:
        raise ValueError(f"No formulas parsed from {path}")
    return formulas


def safe_eval_expr(expr: str, env: dict[str, np.ndarray]) -> np.ndarray:
    """
    Evaluate algebraic expression on numpy arrays in env.
    (Assumes formula.txt is trusted.)
    """
    return np.asarray(eval(expr, {"__builtins__": {}}, dict(env, np=np)), dtype=np.float64)


def compute_A_from_D(Ddata: dict[str, np.ndarray], A_formulas: OrderedDict) -> dict[str, np.ndarray]:
    A = {}
    for key, expr in A_formulas.items():
        A[key] = safe_eval_expr(expr, Ddata)
    return A


def eval_Z_formula_string(formula: str, Z: dict[str, np.ndarray]) -> np.ndarray:
    """
    Evaluate X formula in terms of Z pseudo-values.
    """
    expr = str(formula)
    for k in sorted(Z.keys(), key=len, reverse=True):
        expr = expr.replace(k, f"Z['{k}']")
    return np.asarray(eval(expr, {"__builtins__": {}}, {"Z": Z, "np": np}), dtype=np.float64)


def eval_composite_formula_string(formula: str, X: dict[str, np.ndarray]) -> np.ndarray:
    expr = str(formula)
    for k in sorted(X.keys(), key=len, reverse=True):
        expr = expr.replace(k, f"X['{k}']")
    return np.asarray(eval(expr, {"__builtins__": {}}, {"X": X, "np": np}), dtype=np.float64)


def trim_for_equal_blocks(data: dict[str, np.ndarray], keys: list[tuple[str, int]], nblocks: int):
    """
    For block jackknife with equal block sizes: trim N to (N//nblocks)*nblocks.
    """
    N = len(keys)
    if nblocks <= 1:
        return data, keys

    per_block = N // nblocks
    N_adj = per_block * nblocks
    if N_adj <= 0:
        raise ValueError(f"nblocks={nblocks} too large for N={N}")

    if N_adj != N:
        logger.info(f"Trimming samples for equal blocks: {N} -> {N_adj} (nblocks={nblocks})")
        for k in list(data.keys()):
            data[k] = data[k][:N_adj]
        keys = keys[:N_adj]

    return data, keys


# ----------------------------
# Pipeline stages
# ----------------------------
def process_uds_output(data: dict[str, np.ndarray], formulas: dict, beta: float, *,
                       nblocks: int, params_for_eval: dict,
                       NcNf: int, Nt: int,
                       out_flucdir: str, Ns: int) -> dict[str, np.ndarray]:
    Z = {}
    for key, formula in formulas.items():
        Z[key], _, _, _ = block_jackknife_estimate(data, formula, nblocks, **params_for_eval)

        jkmean, jkstd = jackknife_stats(Z[key])
        scaling = determine_scaling_factor(key, NcNf=NcNf, Nt=Nt)
        mean, err = scaling * jkmean, scaling * jkstd

        output_results(
            key, float(mean), float(err), float(beta),
            out_flucdir=out_flucdir, Ns=Ns, Nt=Nt
        )
    return Z


def process_BQS_output(Z: dict[str, np.ndarray], formulas: dict, beta: float, *,
                       NcNf: int, Nt: int,
                       out_flucdir: str, Ns: int) -> dict[str, np.ndarray]:
    X = {}
    for key, formula in formulas.items():
        scaling = determine_scaling_factor(key, NcNf=NcNf, Nt=Nt)
        X[key] = scaling * eval_Z_formula_string(formula, Z)

        jkmean, jkstd = jackknife_stats(X[key])
        output_results(
            key, float(jkmean), float(jkstd), float(beta),
            out_flucdir=out_flucdir, Ns=Ns, Nt=Nt
        )
    return X


def process_BQScomposite_output(X: dict[str, np.ndarray], formulas: dict, beta: float, *,
                            out_flucdir: str, Ns: int, Nt: int) -> dict[str, dict]:
    C = {}
    for key, formula in formulas.items():
        pseudo = eval_composite_formula_string(formula, X)
        m, e = jackknife_stats(pseudo)
        C[key] = {"mean": float(m), "std_error": float(e)}

        output_results(
            key, float(m), float(e), float(beta),
            out_flucdir=out_flucdir, Ns=Ns, Nt=Nt
        )
    return C


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Read denseObs outpickle, build A* from formula.txt, then compute uds/BQS observables (HISQ: no L5)."
    )
    ap.add_argument("inpickle", help="Input pickle produced by denseObs code (--outpickle).")

    # Required physical inputs from terminal
    ap.add_argument("--beta", type=float, required=True, help="Gauge coupling beta (used to map to T).")
    ap.add_argument("--Ns", type=int, required=True, help="Spatial size Ns (Ls).")
    ap.add_argument("--Nt", type=int, required=True, help="Temporal size Nt.")

    # Jackknife control
    ap.add_argument("--nblocks", type=int, default=1,
                    help="Number of blocks for block jackknife. "
                         "If 1 -> delete-1 jackknife (N pseudo-values). "
                         "If >1 -> block jackknife with nblocks equal blocks (trim N to multiple).")

    # Formula files
    ap.add_argument("--formulas", default="formulascomposite.json", help="JSON file defining composite observables in terms of X*.")

    # Output dirs
    ap.add_argument("--flucdir", default="flucdata", help="Output directory for cumulative append files.")

    args = ap.parse_args()

    Ns   = int(args.Ns)
    Nt   = int(args.Nt)
    NcNf = Nc*Nf
    V4   = Ns**3 * Nt

    beta = float(args.beta)
    if beta not in temperature_map:
        raise ValueError(f"No temperature mapping for beta={beta}. Extend temperature_map.")
    T = float(temperature_map[beta])
    logger.info(f"beta={beta} -> T={T:.3f}")

    entries = load_denseobs_pickle(args.inpickle)
    Ddata, keys = entries_to_data_arrays(entries)
    logger.info(f"Loaded {len(keys)} (stream,config) samples from denseObs pickle.")

    # Build A’s from D’s
    A_formulas = read_formula_txt(Aformulas)
    Adata = compute_A_from_D(Ddata, A_formulas)

    # Merge into one dict for Z-stage formulas
    data = dict(Ddata)
    data.update(Adata)

    # If block jackknife, trim to equal blocks
    nblocks = int(args.nblocks)
    if nblocks < 1:
        raise ValueError("--nblocks must be >= 1")
    data, keys = trim_for_equal_blocks(data, keys, nblocks)

    # These are available to your Z-formulas as symbols if needed
    params_for_eval = {
        "NcNf": float(NcNf),
        "V4": float(V4),
    }

    udsformulas       = readJSON(uds_formulas) 
    bqsformulas       = readJSON(bqs_formulas) 
    compositeformulas = readJSON(args.formulas) 

    # Run pipeline
    Z = process_uds_output(
        data, udsformulas, beta,
        nblocks=nblocks,
        params_for_eval=params_for_eval,
        NcNf=NcNf, Nt=Nt,
        out_flucdir=args.flucdir, Ns=Ns
    )
    X = process_BQS_output(
        Z, bqsformulas, beta,
        NcNf=NcNf, Nt=Nt,
        out_flucdir=args.flucdir, Ns=Ns
    )
    _ = process_BQScomposite_output(
        X, compositeformulas, beta,
        out_flucdir=args.flucdir, Ns=Ns, Nt=Nt
    )

    logger.info("Done.")


if __name__ == "__main__":
    main()
