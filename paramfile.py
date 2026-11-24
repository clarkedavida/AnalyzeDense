#
# paramfile.py
#
# D. Clarke
#
# Reads the run parameters shared by make_table.py and cumulants.py. By default
# both read AnalyzeDense.param next to this file; either script takes --param
# to read another file instead. The format is one "key = value" per line, with
# '#' starting a comment:
#
#   Ns      = 40      # spatial extent
#   Nt      = 8       # temporal extent
#   Nc      = 3       # number of colors
#   rooting = 1/4     # staggered rooting factor
#   workers = 4       # processes make_table.py uses to read DenseCode files
#   beta    = 6.26    # gauge coupling, mapped to T in cumulants.py
#   nblocks = 20      # jackknife blocks in cumulants.py; 1 = delete-1
#
# Real-valued parameters may be written as fractions, e.g. 1/4. read_params also
# returns the derived NfNc = rooting * Nc, the normalization the code uses.
#

import os
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PARAM = os.path.join(HERE, "AnalyzeDense.param")


def real(val: str) -> float:
    """A float, also accepting a fraction such as 1/4."""
    return float(Fraction(val))


# Every key that must appear in a parameter file, and how to read its value.
PARAM_TYPES = {"Ns": int, "Nt": int, "Nc": int, "rooting": real, "workers": int, "beta": real, "nblocks": int}


def read_params(path: str = DEFAULT_PARAM) -> dict:
    """
    Read a parameter file → {key: value}, plus the derived NfNc = rooting * Nc.
    Unknown, repeated or missing keys are errors.
    """
    params = {}
    with open(path) as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError(f"{path}:{lineno}: expected 'key = value', got {raw.strip()!r}")
            key, val = (x.strip() for x in line.split("=", 1))
            if key not in PARAM_TYPES:
                raise ValueError(f"{path}:{lineno}: unknown parameter {key!r} "
                                 f"(known: {', '.join(PARAM_TYPES)})")
            if key in params:
                raise ValueError(f"{path}:{lineno}: {key} is set more than once")
            try:
                params[key] = PARAM_TYPES[key](val)
            except (ValueError, ZeroDivisionError):
                kind = "number" if PARAM_TYPES[key] is real else PARAM_TYPES[key].__name__
                raise ValueError(f"{path}:{lineno}: {key} = {val!r} is not a valid {kind}") from None
    missing = [k for k in PARAM_TYPES if k not in params]
    if missing:
        raise ValueError(f"{path}: missing parameters {missing}")
    params["NfNc"] = params["rooting"] * params["Nc"]
    return params


def add_param_argument(ap) -> None:
    ap.add_argument("--param", default=DEFAULT_PARAM,
                    help="parameter file with Ns, Nt, Nc, rooting, workers, beta and nblocks "
                         "(default AnalyzeDense.param next to this script)")
