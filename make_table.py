#!/usr/bin/env python3
#
# make_table.py
#
# J. Goswami, C. Schmidt, D. Clarke
#
# Step 1 of the analysis. Reads per-configuration measurements from the sources
# listed in a sources file (see sources.py), currently
#   - DenseCode text output (dens* files per stream),
#   - SIMULATeQCD Taylor-measurement output (<mass>_taylor* files per stream), and
#   - old-style GMP binary files (e.g. dens10.bin),
# and writes one table with one row per configuration and one column per
# A-observable (A002, A011, ..., A400). cumulants.py turns that table into
# cumulants.
#
# For DenseCode and SIMULATeQCD output, the D-composites of each configuration are
# built from the noise vectors with unbiased U-statistics, then converted to
# A-observables using formulas/formula.txt. SIMULATeQCD files are first turned into
# the same per-vector table as a DenseCode file, so both share everything after that.
#
# Usage:
#   python3 make_table.py SOURCES --param FILE --out table.txt [--rebuild]
#
# The table is rewritten on every run from the sources as they are listed now. The
# D-composites of each DenseCode config are kept in a cache next to the table
# (table.cache.json), so a run only reads configs that are new or whose files
# changed. See Cache below for when the cache is discarded; --rebuild ignores it.
#
# Ns, Nt, Nc, rooting and workers come from the parameter file given with --param
# (see paramfile.py).
#

import io
import os
import re
import json
import hashlib
import glob
import fnmatch
import argparse
from collections import Counter, OrderedDict

import numpy as np
import pandas as pd

import latqcdtools.base.logger as logger
from latqcdtools.base.check import checkEqualLengths
from latqcdtools.base.speedify import parallel_function_eval

from paramfile import read_params, add_param_argument
from sources import Key, read_sources, string, number, one_path, dir_globs, choice

# Part of the cache's meta: changing it discards every cache. The cache is keyed by stream
# name, so it changes whenever stream names do (2026-12-07: canonical stream names).
VERSION = "DOBS_JSONL_v2_unbiased_pools_2026-03-04_softExtra_streams_2026-12-07"
HERE = os.path.dirname(os.path.abspath(__file__))
A_FORMULAS = os.path.join(HERE, "formulas", "formula.txt")


# =============================================================================
# Per-noise-vector output: file names
# =============================================================================
# Stream and configuration from a file name: ..._<stream>.<config>, where <stream> is
# digits (DenseCode, e.g. dens1..._000.6300), s<digits> (SIMULATeQCD, e.g. ..._s1.1480)
# or a single letter. With stream = dir in the sources file, the stream is the
# directory name instead and only <config> is taken from the file name.
DENS_NAME = re.compile(r'.*?(?:_(?P<stream_num>s?\d+)|(?P<stream>[A-Za-z]))\.(?P<config>\d+)(?:\.d)?\Z')
CONFIG_NAME = re.compile(r'.*\.(?P<config>\d+)(?:\.d)?\Z')

# A stream is identified by a letter and a number, e.g. s33, whatever comes before it:
# the directories _s33 and run_l6416f21b7010m00132m0357_s33 and the SIMULATeQCD file
# ..._s33.1480 all name stream s33, so the same stream gets the same name from every
# source, and duplicate configurations are recognized. A name of digits only (DenseCode
# files ..._33.100 that drop the letter) gets the source's stream_letter, if it has one.
# Any other name (e.g. 000, or a directory str0) is kept as it is.
STREAM_ID = re.compile(r'(?:\A|_)(?P<id>[A-Za-z]\d+)\Z')


def canonical_stream(name: str, letter: str = None) -> str:
    """Stream name as used in the table: _s33 -> s33; 33 -> s33 with letter s."""
    m = STREAM_ID.search(name)
    if m:
        return m.group('id')
    if letter and name.isdigit():
        return letter + name
    return name


def parse_stream_config(fname: str, stream: str = None, letter: str = None) -> tuple[str, int]:
    """
    (stream, config) of a file; with stream given (the directory name), only the config
    is parsed. The stream name is made canonical (see canonical_stream).
    """
    m = (CONFIG_NAME if stream else DENS_NAME).match(os.path.basename(fname))
    if not m:
        raise ValueError(f"Unrecognized measurement filename: {os.path.basename(fname)}")
    name = stream or m.group('stream_num') or m.group('stream')
    return canonical_stream(name, letter), int(m.group('config'))


def stream_sort_key(s: str):
    """Natural order: 2 before 10, s2 before s10."""
    return tuple(int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s))


def check_newline(path: str) -> None:
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            raise ValueError("empty file")
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) != b"\n":
            raise ValueError("does not end with a newline (truncated write?)")


# Measured traces are divided by 3V and are O(1) at most. Anything this large is garbage that
# isfinite misses: e.g. DenseCode files whose Re column is 1.1552875859220914e+128 on every
# row, which cancels exactly in D2 = r2 - r11 and D4 and so silently gives D2 = D4 = 0.
MAX_ABS_VALUE = 1e50


def check_finite(df: pd.DataFrame) -> pd.DataFrame:
    for col in ('quark_mass', 'Re', 'Im'):
        vals = df[col].to_numpy()
        if not np.isfinite(vals).all():
            raise ValueError(f"NaN/Inf in {col}")
        big = np.abs(vals) > MAX_ABS_VALUE
        if big.any():
            raise ValueError(f"{big.sum()} values in {col} exceed {MAX_ABS_VALUE:g} in magnitude "
                             f"(e.g. {vals[big][0]:.17g}): corrupt output?")
    if (df['opid'] <= 0).any():
        raise ValueError("invalid opid")
    return df


# =============================================================================
# DenseCode text output: one file holds both masses
# =============================================================================
# A checking script once appended its verdict to some DenseCode files, e.g.
#   ✓ run_l6416f21b7054m00129m0348_1.1230: COMPLETE (18216 rows)
# after complete data. Such a last line is dropped if exactly that many rows precede it.
# Any other text (e.g. "✗ ...: INCOMPLETE") still makes the file unreadable.
COMPLETE_LINE = re.compile(rb'\n' + "✓".encode() + rb' \S+: COMPLETE \((?P<n>\d+) rows\)\n\Z')


def read_txt_to_df(path: str) -> pd.DataFrame:
    """DenseCode file → rows (opid, randNo, quark_mass, Re, Im)."""
    check_newline(path)
    with open(path, "rb") as fh:
        fh.seek(max(0, os.path.getsize(path) - 200))
        m = COMPLETE_LINE.search(fh.read())
    src = path
    if m:
        with open(path, "rb") as fh:
            data = fh.read()
        src = io.BytesIO(data[:len(data) - len(m.group(0)) + 1])   # keep the data's last newline
    df = pd.read_csv(
        src, header=None, sep=r'\s+', usecols=[0, 1, 2, 3, 4],
        names=['opid', 'randNo', 'quark_mass', 'Re', 'Im'],
        dtype={'opid': 'int16', 'randNo': 'int32', 'quark_mass': 'float64', 'Re': 'float64', 'Im': 'float64'},
        engine='c', memory_map=not m, na_filter=False
    )
    if m and len(df) != int(m.group('n')):
        raise ValueError(f"{len(df)} rows before the line '...COMPLETE ({m.group('n').decode()} rows)'")
    return check_finite(df)


# =============================================================================
# SIMULATeQCD output (main_taylorMeasurement): one file per mass
# =============================================================================
# Files are named <mass>_<output_file>, e.g. 0.001320_taylor0_l6416f21b7010m00132m0357_s1.1480.
# Each has '# key = value' header lines with the run parameters, a column header
#   # Mass  Random Vector  Operator 1  Operator 11 ...
# and then one line per noise vector: mass, vector, then ( Re Im ) per operator, '#'.
# Values are already divided by 3V like DenseCode's; the files <...>.collected only
# hold means and are not used. SIMULATeQCD numbers an operator by one decimal digit
# per D^-1 factor, digit = (derivative order + 1); DenseCode packs the same digits in
# base 5. Map to DenseCode IDs (from the SIMULATeQCD taylor0.param):
SIMULATEQCD_TO_DENSECODE = {
    1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 11: 6, 21: 11, 22: 12, 23: 13, 24: 14, 31: 16, 32: 17, 33: 18,
    221: 61, 222: 62, 223: 63, 2221: 311, 2222: 312,
}
_SQ_PUNCT = str.maketrans("()#", "   ")
SQ_MASS_PREFIX = re.compile(r'^[0-9.eE+-]+_')


def read_simulateqcd_file(path: str, expect: dict) -> pd.DataFrame:
    """
    One SIMULATeQCD file → rows (opid, randNo, quark_mass, Re, Im) with DenseCode opids.
    The header must match expect: Lattice = Ns Ns Ns Nt, beta, conf_nr = config, and
    the file must hold at least num_random_vectors vectors (else it is still being written).
    """
    check_newline(path)
    header, ids, rows = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                if "Random Vector" in line:
                    ids = [int(x) for x in re.findall(r"Operator (\d+)", line)]
                elif "=" in line:
                    k, v = line[1:].split("=", 1)
                    header[k.strip()] = v.strip()
            elif line.strip():
                rows.append(line)
    if ids is None:
        raise ValueError("no '# Mass Random Vector Operator ...' column header")
    try:
        lattice = [int(x) for x in header["Lattice"].split()]
        beta, conf_nr, nvec = float(header["beta"]), int(header["conf_nr"]), int(header["num_random_vectors"])
    except (KeyError, ValueError) as e:
        raise ValueError(f"bad or missing header entry: {e}") from None
    Ns, Nt = expect["Ns"], expect["Nt"]
    if lattice != [Ns, Ns, Ns, Nt]:
        raise ValueError(f"Lattice = {header['Lattice']}, but the parameter file has Ns={Ns} Nt={Nt}")
    if not np.isclose(beta, expect["beta"], rtol=0, atol=1e-6):
        raise ValueError(f"beta = {beta}, but the parameter file has beta={expect['beta']}")
    if conf_nr != expect["config"]:
        raise ValueError(f"conf_nr = {conf_nr}, but the file name says {expect['config']}")
    if len(rows) < nvec:
        raise ValueError(f"only {len(rows)} of {nvec} noise vectors (still running?)")

    ncol = 2 + 2 * len(ids)
    vals = np.array(" ".join(rows).translate(_SQ_PUNCT).split(), dtype=np.float64)
    if vals.size != len(rows) * ncol:
        raise ValueError(f"expected {ncol} numbers per line")
    vals = vals.reshape(len(rows), ncol)
    parts = []
    for k, sq_id in enumerate(ids):
        if sq_id in SIMULATEQCD_TO_DENSECODE:
            parts.append(pd.DataFrame({
                'opid': np.full(len(rows), SIMULATEQCD_TO_DENSECODE[sq_id], dtype=np.int16),
                'randNo': vals[:, 1].astype(np.int32), 'quark_mass': vals[:, 0],
                'Re': vals[:, 2 + 2*k], 'Im': vals[:, 3 + 2*k]}))
    if not parts:
        raise ValueError(f"none of the operators {ids} is known")
    return check_finite(pd.concat(parts, ignore_index=True))


def read_simulateqcd(paths: list[str], expect: dict) -> pd.DataFrame:
    """The files of one SIMULATeQCD run (one per mass) → one table like a DenseCode file."""
    dfs = []
    for p in paths:
        try:
            dfs.append(read_simulateqcd_file(p, expect))
        except ValueError as e:
            raise ValueError(f"{os.path.basename(p)}: {e}") from None
    return pd.concat(dfs, ignore_index=True)


def check_complete(df: pd.DataFrame, needed_opids) -> int:
    """
    Check that a DenseCode file is a complete (opid x mass x noise vector) grid and
    return its number of noise vectors N. Every (opid, mass) block must hold the noise
    vectors 0..N-1 exactly once, with the same N for all blocks, there must be exactly
    two masses (light and strange), and every opid in needed_opids must be present.
    """
    masses = np.round(df['quark_mass'].to_numpy(), 12)
    if np.unique(masses).size != 2:
        raise ValueError(f"expected 2 quark masses, found {np.unique(masses).tolist()}")
    missing = sorted(set(needed_opids) - set(df['opid']))
    if missing:
        raise ValueError(f"missing opids {missing}")
    sizes = {}
    for (opid, m), r in df.groupby([df['opid'], masses])['randNo']:
        idx = np.sort(r.to_numpy())
        if not np.array_equal(idx, np.arange(idx.size)):
            dup = np.unique(idx[1:][idx[1:] == idx[:-1]])
            raise ValueError(f"opid {opid} mass {m:g}: noise vectors are not 0..{idx.size - 1} "
                             f"(range {idx[0]}..{idx[-1]}, duplicates {dup[:5].tolist()})")
        sizes[(opid, m)] = idx.size
    if len(set(sizes.values())) != 1:
        raise ValueError(f"blocks have different numbers of noise vectors: {sorted(set(sizes.values()))}")
    for opid in set(df['opid']):
        if sum(1 for o, _ in sizes if o == opid) != 2:
            raise ValueError(f"opid {opid} is not measured at both masses")
    return next(iter(sizes.values()))


# DenseCode operator IDs and which part (Re/Im) of each trace we use
BASE_TO_OPID = {'r1': 2, 'r2': 3, 'r3': 4, 'r4': 5, 'r11': 12, 'r13': 14, 'r21': 13, 'r22': 18,
                'r111': 62, 'r211': 63, 'r1111': 312}
OPS = [
    ('r2_ll', 'Re'), ('r2_ss', 'Re'), ('r3_ll', 'Im'), ('r3_ss', 'Im'), ('r13_ll', 'Re'), ('r13_ss', 'Re'),
    ('r11_ll', 'Re'), ('r11_ss', 'Re'), ('r21_ll', 'Im'), ('r21_ss', 'Im'), ('r4_ll', 'Re'), ('r4_ss', 'Re'),
    ('r22_ll', 'Re'), ('r22_ss', 'Re'), ('r111_ll', 'Im'), ('r111_ss', 'Im'),
    ('r211_ll', 'Re'), ('r211_ss', 'Re'), ('r1111_ll', 'Re'), ('r1111_ss', 'Re'),
]
TERMS_TO_COPY = {'r21_ll': 'r12_ll', 'r21_ss': 'r12_ss', 'r211_ll': 'r112_ll', 'r211_ss': 'r112_ss'}


def select_series(conf_df: pd.DataFrame, opid: int, mass_tag: str, col: str, mass_atol: float = 1e-12) -> np.ndarray:
    """Values of one operator for the light (ml) or strange (ms) mass, sorted by noise vector."""
    vals = conf_df.loc[conf_df['opid'] == opid, 'quark_mass'].to_numpy()
    if vals.size == 0:
        raise ValueError(f"No rows for opid={opid}")
    uniq = np.unique(np.round(vals, 12))
    target = float(np.min(uniq)) if mass_tag == 'ml' else float(np.max(uniq))
    sub = conf_df[(conf_df['opid'] == opid) &
                  (np.isclose(conf_df['quark_mass'], target, rtol=0.0, atol=mass_atol))][['randNo', col]]
    if sub.empty:
        raise ValueError("Empty selection for requested opid/mass_tag")
    return sub.sort_values('randNo')[col].to_numpy()


# opids needed from the main files (D1..D4 pool) and from the D1-only extra files
MAIN_OPIDS = sorted(set(BASE_TO_OPID.values()))
EXTRA_OPIDS = [BASE_TO_OPID['r1']]


def runs_of_config(paths: list[str], fmt: str) -> dict[str, list[str]]:
    """
    Group the files of one configuration into runs → {run name: files}. A DenseCode run
    is one file; a SIMULATeQCD run is one file per mass, which share the name after
    the <mass>_ prefix.
    """
    runs = {}
    for p in paths:
        name = os.path.basename(p)
        if fmt == "simulateqcd":
            name = SQ_MASS_PREFIX.sub("", name)
        runs.setdefault(name, []).append(p)
    return runs


def read_config(paths: list[str], extra_pattern: str, fmt: str = "densecode",
                expect: dict = None) -> dict[str, np.ndarray]:
    """
    Read all files of one configuration and return the per-noise-vector arrays R.
    Runs whose files match extra_pattern are D1-only runs (independent noise vectors);
    only their opid 2 rows are used. Exactly one other run (the main run) must be
    present; it gives all operators on a shared set of noise vectors. fmt is
    "densecode" or "simulateqcd"; expect (Ns, Nt, beta, config) is checked against
    SIMULATeQCD file headers.
    """
    main, extras = [], []
    for name, files in sorted(runs_of_config(paths, fmt).items()):
        is_extra = fnmatch.fnmatch(os.path.basename(files[0]), extra_pattern)
        try:
            df = read_txt_to_df(files[0]) if fmt == "densecode" else read_simulateqcd(files, expect)
            check_complete(df, EXTRA_OPIDS if is_extra else MAIN_OPIDS)
        except ValueError as e:
            raise ValueError(f"{name}: {e}") from None
        (extras if is_extra else main).append(df)
    if len(main) != 1:
        raise ValueError(f"expected exactly one main run, found {len(main)}")
    df_dn = main[0]

    R = {}
    for term, col in OPS:
        R[term] = select_series(df_dn, BASE_TO_OPID[term.split('_')[0]], 'ml' if term.endswith('_ll') else 'ms', col)
    for old_term, new_term in TERMS_TO_COPY.items():
        R[new_term] = R[old_term]

    # D1 pools: shared (same noise vectors as D2/D3/D4), independent (extra files), all.
    # Each extra file is selected separately so light and strange stay paired per vector.
    R['r1_ll_sh'] = select_series(df_dn, BASE_TO_OPID['r1'], 'ml', 'Im')
    R['r1_ss_sh'] = select_series(df_dn, BASE_TO_OPID['r1'], 'ms', 'Im')
    for tag, mass in (('ll', 'ml'), ('ss', 'ms')):
        R[f'r1_{tag}_ind'] = np.concatenate(
            [select_series(df_x, BASE_TO_OPID['r1'], mass, 'Im') for df_x in extras] or [np.array([])])
        R[f'r1_{tag}'] = np.concatenate([R[f'r1_{tag}_sh'], R[f'r1_{tag}_ind']])
    return R


# =============================================================================
# Unbiased estimators of products over noise vectors
# =============================================================================
def _mean_arr(a: np.ndarray) -> float:
    return float(np.mean(a)) if a.size else np.nan


def Obsmean(obj):
    if isinstance(obj, dict):
        return {k: _mean_arr(v) for k, v in obj.items()}
    return _mean_arr(np.asarray(obj))


def _u_stat_single_power(a: np.ndarray, k: int) -> float:
    """Unbiased estimator of <a>^k: average over distinct noise vectors."""
    n = a.size
    if k == 1:
        return _mean_arr(a)
    if n < k:
        return np.nan
    s1 = float(np.sum(a))
    if k == 2:
        s2 = float(np.sum(a*a))
        return (s1*s1 - s2) / (n*(n-1))
    if k == 3:
        s2 = float(np.sum(a*a)); s3 = float(np.sum(a*a*a))
        return (s1**3 - 3*s1*s2 + 2*s3) / (n*(n-1)*(n-2))
    if k == 4:
        s2 = float(np.sum(a*a)); s3 = float(np.sum(a*a*a)); s4 = float(np.sum(a*a*a*a))
        num = (s1**4 - 6*s1*s1*s2 + 3*s2*s2 + 8*s1*s3 - 6*s4)
        return num / (n*(n-1)*(n-2)*(n-3))
    raise ValueError("k must be 1..4")


def _u_stat_mix(arrs: list[np.ndarray]) -> float:
    """
    Unbiased estimator of <a0><a1>...: average over distinct noise vectors.
    Only valid for equal-length arrays aligned element by element (same noise vector
    in the same slot).
    """
    k = len(arrs)
    if k == 1:
        return _u_stat_single_power(np.asarray(arrs[0]), 1)
    A = [np.asarray(a) for a in arrs]
    checkEqualLengths(*A)
    n = A[0].size
    if n < k:
        return np.nan
    s = [float(np.sum(x)) for x in A]
    def S2(i, j): return float(np.sum(A[i]*A[j]))
    def S3(i, j, k): return float(np.sum(A[i]*A[j]*A[k]))
    def S4(i, j, k, l): return float(np.sum(A[i]*A[j]*A[k]*A[l]))
    if k == 2:
        return (s[0]*s[1] - S2(0, 1)) / (n*(n-1))
    if k == 3:
        num = (s[0]*s[1]*s[2]
               - (S2(0, 1)*s[2] + S2(0, 2)*s[1] + S2(1, 2)*s[0])
               + 2*S3(0, 1, 2))
        return num / (n*(n-1)*(n-2))
    if k == 4:
        S12, S13, S14 = S2(0, 1), S2(0, 2), S2(0, 3)
        S23, S24, S34 = S2(1, 2), S2(1, 3), S2(2, 3)
        S123, S124, S134, S234 = S3(0, 1, 2), S3(0, 1, 3), S3(0, 2, 3), S3(1, 2, 3)
        S1234 = S4(0, 1, 2, 3)
        num = (s[0]*s[1]*s[2]*s[3]
               - (S12*s[2]*s[3] + S13*s[1]*s[3] + S14*s[1]*s[2]
                  + S23*s[0]*s[3] + S24*s[0]*s[2] + S34*s[0]*s[1])
               + (S12*S34 + S13*S24 + S14*S23)
               + 2*(S123*s[3] + S124*s[2] + S134*s[1] + S234*s[0])
               - 6*S1234)
        return num / (n*(n-1)*(n-2)*(n-3))
    raise ValueError("len(arrs) must be 1..4")


def ObsunbProduct(objs_tuple, power_or_one: int = 1):
    objs = list(objs_tuple)
    if all(isinstance(o, dict) for o in objs):
        keys = sorted(set(objs[0]).intersection(*objs[1:])) if len(objs) > 1 else sorted(objs[0].keys())
        out = {}
        for k in keys:
            arrs = [np.asarray(o[k]) for o in objs]
            out[k] = _u_stat_single_power(arrs[0], power_or_one) if len(arrs) == 1 else _u_stat_mix(arrs)
        return out
    arrs = [np.asarray(o) for o in objs]
    return _u_stat_single_power(arrs[0], power_or_one) if len(arrs) == 1 else _u_stat_mix(arrs)


# =============================================================================
# D-operators and D-composites
# =============================================================================
def build_Dops(results: dict) -> dict:
    """
    D-operator noise arrays per (stream, config) key. D1 comes in three pools:
      *_sh  : measured with D2/D3/D4 (shared noise vectors)
      *_ind : from the D1-only files (independent noise vectors, may be empty)
      *_all : shared + independent
    By isospin symmetry d == u.
    """
    required = ['r1_ll', 'r1_ss', 'r1_ll_ind', 'r1_ss_ind', 'r1_ll_sh', 'r1_ss_sh',
                'r2_ll', 'r2_ss', 'r3_ll', 'r3_ss', 'r4_ll', 'r4_ss',
                'r11_ll', 'r11_ss', 'r12_ll', 'r12_ss', 'r13_ll', 'r13_ss', 'r22_ll', 'r22_ss',
                'r111_ll', 'r111_ss', 'r112_ll', 'r112_ss', 'r1111_ll', 'r1111_ss']
    out = {name: {} for name in
           ['D1uops_all', 'D1dops_all', 'D1sops_all', 'D1uops_ind', 'D1dops_ind', 'D1sops_ind',
            'D1uops_sh', 'D1dops_sh', 'D1sops_sh', 'D2uops', 'D2dops', 'D2sops',
            'D3uops', 'D3dops', 'D3sops', 'D4uops', 'D4dops', 'D4sops']}
    for key, R in results.items():
        missing = [k for k in required if k not in R]
        if missing:
            raise KeyError(f"Missing terms for {key}: {missing}")
        for pool, suffix in [('all', ''), ('ind', '_ind'), ('sh', '_sh')]:
            out[f'D1uops_{pool}'][key] = R['r1_ll' + suffix]
            out[f'D1dops_{pool}'][key] = out[f'D1uops_{pool}'][key]
            out[f'D1sops_{pool}'][key] = R['r1_ss' + suffix]
        for f, tag in [('u', 'll'), ('s', 'ss')]:
            out[f'D2{f}ops'][key] = R[f'r2_{tag}'] - R[f'r11_{tag}']
            out[f'D3{f}ops'][key] = R[f'r3_{tag}'] - 3*R[f'r12_{tag}'] + 2*R[f'r111_{tag}']
            out[f'D4{f}ops'][key] = (R[f'r4_{tag}'] - 4*R[f'r13_{tag}'] - 3*R[f'r22_{tag}']
                                     + 12*R[f'r112_{tag}'] - 6*R[f'r1111_{tag}'])
        for n in (2, 3, 4):
            out[f'D{n}dops'][key] = out[f'D{n}uops'][key]
    return out


def dmul(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: float(a[k])*float(b[k]) for k in set(a) & set(b)}
    if isinstance(a, dict):
        s = float(b); return {k: float(v)*s for k, v in a.items()}
    if isinstance(b, dict):
        s = float(a); return {k: s*float(v) for k, v in b.items()}
    return float(a)*float(b)


def compute_composites(base: dict, Ns: float, Nt: float, NfNc: float) -> dict[str, dict]:
    """
    Composite D-observables for every (stream, config) in base → {name: {key: value}}.

    Approximation:
      - All D1 operators (u/d/s) are noise-correlated with each other, so products
        involving only D1 use joint U-statistics.
      - D1 is treated as noise-independent of D2/D3/D4, so those factors are
        factorized as means.
    """
    Dops = build_Dops(base)
    V = float((Ns ** 3) * Nt * NfNc)

    D1u, D1d, D1s = Dops['D1uops_all'], Dops['D1dops_all'], Dops['D1sops_all']
    D2u, D2d, D2s = Dops['D2uops'], Dops['D2dops'], Dops['D2sops']
    D3d, D3s = Dops['D3dops'], Dops['D3sops']
    D4u, D4s = Dops['D4uops'], Dops['D4sops']

    mean = Obsmean
    def uprod(*ds, k=1): return ObsunbProduct(ds, k)

    D1u_m, D1s_m = mean(D1u), mean(D1s)
    D1d_m = D1u_m
    D2u_m, D2s_m = mean(D2u), mean(D2s)
    D2d_m = D2u_m

    c = OrderedDict()
    # 2nd order
    c['D1s2']  = dmul(-V, uprod(D1s, k=2))
    c['D11ud'] = dmul(-V, uprod(D1u, k=2))
    c['D11us'] = dmul(-V, uprod(D1u, D1s))
    # 4th order, strange
    c['D1s4']    = dmul(V**3, uprod(D1s, k=4))
    c['D1s2D2s'] = dmul(-V**2, dmul(D2s_m, uprod(D1s, k=2)))
    c['D1sD3s']  = dmul(-V, dmul(D1s_m, mean(D3s)))
    c['D2s2']    = dmul(V, uprod(D2s, k=2))
    # 4th order, light × strange
    c['D1dD1s3']   = dmul(V**3, uprod(D1u, D1s, D1s, D1s))
    c['D1dD1sD2s'] = dmul(-V**2, dmul(D2s_m, uprod(D1u, D1s)))
    c['D1dD3s']    = dmul(-V, dmul(D1d_m, mean(D3s)))
    c['D1d2D1s2']  = dmul(V**3, uprod(D1u, D1u, D1s, D1s))
    c['D1d2D2s']   = dmul(-V**2, dmul(D2s_m, uprod(D1u, k=2)))
    c['D1s2D2d']   = dmul(-V**2, dmul(D2u_m, uprod(D1s, k=2)))
    c['D2dD2s']    = dmul(V, dmul(mean(D2d), mean(D2s)))
    c['D1d3D1s']   = dmul(V**3, uprod(D1u, D1u, D1u, D1s))
    c['D1dD1sD2d'] = dmul(-V**2, dmul(D2d_m, uprod(D1d, D1s)))
    c['D1sD3d']    = dmul(-V, dmul(D1s_m, mean(D3d)))
    # 4th order, light
    c['D1d4']    = dmul(V**3, uprod(D1u, k=4))
    c['D1d2D2d'] = dmul(-V**2, dmul(D2u_m, uprod(D1u, k=2)))
    c['D1dD3d']  = dmul(-V, dmul(D1d_m, mean(D3d)))
    c['D2d2']    = dmul(V, uprod(D2u, k=2))
    # mixed quadruples
    c['D1dD1s2D1u'] = dmul(V**3, uprod(D1u, D1u, D1s, D1s))
    c['D1dD1uD2s']  = dmul(-V**2, dmul(D2s_m, uprod(D1u, k=2)))
    c['D1d2D1sD1u'] = dmul(V**3, uprod(D1u, D1u, D1u, D1s))
    c['D1sD1uD2d']  = dmul(-V**2, dmul(D2d_m, uprod(D1s, D1u)))

    # Plain means, and names that are equal by isospin symmetry (d == u)
    composites = {
        **c, 'D2s': D2s_m, 'D4s': mean(D4s), 'D2u': D2u_m, 'D2d': D2d_m, 'D4d': mean(D4u), 'D4u': mean(D4u),
    }
    aliases = {
        'D1u2': 'D11ud', 'D1d2': 'D11ud', 'D11ds': 'D11us',
        'D1s3D1u': 'D1dD1s3', 'D1sD1uD2s': 'D1dD1sD2s', 'D1uD3s': 'D1dD3s',
        'D1s2D1u2': 'D1d2D1s2', 'D1s2D2u': 'D1s2D2d', 'D1u2D2s': 'D1d2D2s', 'D2sD2u': 'D2dD2s',
        'D1sD1u3': 'D1d3D1s', 'D1sD1uD2u': 'D1dD1sD2d', 'D1sD3u': 'D1sD3d',
        'D1u4': 'D1d4', 'D1u2D2u': 'D1d2D2d', 'D1uD3u': 'D1dD3d', 'D2u2': 'D2d2',
        'D1dD1sD1u2': 'D1d2D1sD1u', 'D1dD1sD2u': 'D1sD1uD2d',
        'D1d3D1u': 'D1d4', 'D1dD1u3': 'D1d4', 'D1dD1uD2d': 'D1d2D2d', 'D1dD1uD2u': 'D1d2D2d',
        'D1uD3d': 'D1dD3d', 'D1dD3u': 'D1dD3d', 'D1d2D1u2': 'D1d4',
        'D1d2D2u': 'D1d2D2d', 'D1u2D2d': 'D1d2D2d', 'D2dD2u': 'D2d2',
    }
    for alias, name in aliases.items():
        composites[alias] = composites[name]
    return composites


# =============================================================================
# Cache of D-composites between runs
# =============================================================================
def file_fingerprint(paths: list[str]) -> str:
    """
    Short hash of the names, sizes and modification times of the files of one config.
    It changes when a file is added, removed, rewritten or replaced.
    """
    h = hashlib.sha1()
    for p in paths:
        st = os.stat(p)
        h.update(f"{os.path.abspath(p)} {st.st_size} {st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


class Cache:
    """
    D-composites per (stream, config) from earlier runs, stored as JSON next to the table.
    An entry is used only while the fingerprint of the config's files is unchanged. The
    whole cache is discarded when VERSION or a parameter the D-composites depend on
    (Ns, Nt, NfNc) changed. A-observables are not cached: they are cheap to get from the
    D-composites, so editing formulas/formula.txt does not need a rebuild.
    The file written by save() holds only the configs used in this run.
    """

    def __init__(self, path: str, par: dict, rebuild: bool = False):
        self.path = path
        self.meta = {"version": VERSION, "Ns": par["Ns"], "Nt": par["Nt"], "NfNc": par["NfNc"]}
        self.old, self.new = {}, {}
        if rebuild or not os.path.exists(path):
            return
        try:
            with open(path) as fh:
                data = json.load(fh)
        except ValueError as e:
            logger.warn(f"cannot read {path} ({e}): reading all configs")
            return
        if data.get("meta") != self.meta:
            logger.info(f"{path} was made with {data.get('meta')}, now {self.meta}: reading all configs")
            return
        names = data["names"]
        for k, (fp, vals) in data["configs"].items():
            s, c = k.rsplit(" ", 1)
            self.old[(s, int(c))] = (fp, dict(zip(names, vals)))

    def get(self, key, fp):
        """D-composites of key if its files are unchanged, else None."""
        hit = self.old.get(key)
        if hit is None or hit[0] != fp:
            return None
        self.new[key] = hit
        return hit[1]

    def put(self, key, fp, D):
        self.new[key] = (fp, D)

    def save(self):
        if not self.new:
            return
        names = list(next(iter(self.new.values()))[1])
        data = {"meta": self.meta, "names": names,
                "configs": {f"{s} {c}": [fp, [D[n] for n in names]]
                            for (s, c), (fp, D) in sorted(self.new.items())}}
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(data, fh, separators=(",", ":"))
        os.replace(tmp, self.path)     # never leave a half-written cache
        logger.info(f"cached D-composites of {len(self.new)} configs -> {self.path}")


def _config_task(task):
    stream, cfg, paths, s, fp = task
    try:
        R = read_config(paths, s['extra_pattern'], s['fmt'], dict(s, config=cfg))
        comps = compute_composites({(stream, cfg): R}, s['Ns'], s['Nt'], s['NfNc'])
        nvec = (len(R['r1_ll_sh']), len(R['r1_ll_ind']))
        return stream, cfg, {name: float(m[(stream, cfg)]) for name, m in comps.items()}, nvec, fp, None
    except Exception as e:
        return stream, cfg, None, None, fp, f"{type(e).__name__}: {e}"


def scan_configs(stream_dirs: list[str], pattern: str, extra_pattern: str, stream_from: str = "file",
                 letter: str = None):
    """
    Files of every configuration in stream_dirs → list of (stream, config, sorted paths).
    Each directory is one stream, named from the file names or (stream_from = "dir")
    after the directory, made canonical with letter (see canonical_stream). Files whose
    names end in anything but .<config> are ignored. Directories without matching files
    are skipped quietly, so one glob such as _s* can cover streams measured with
    different codes, each in its own section.
    """
    found, empty = [], []
    for d in stream_dirs:
        label = os.path.basename(os.path.normpath(d)) if stream_from == "dir" else None
        by_cfg = {}
        for pat in (pattern, extra_pattern):
            for p in glob.glob(os.path.join(d, pat)):
                try:
                    _, c = parse_stream_config(p, label, letter)
                except ValueError:
                    continue
                by_cfg.setdefault(c, set()).add(p)
        if not by_cfg:
            empty.append(os.path.basename(os.path.normpath(d)))
            continue
        stream, _ = parse_stream_config(sorted(by_cfg[min(by_cfg)])[0], label, letter)
        found += [(stream, c, sorted(by_cfg[c])) for c in sorted(by_cfg)]
    if empty:
        logger.info(f"{len(empty)} of {len(stream_dirs)} directories have no files matching "
                    f"{pattern} or {extra_pattern}: {' '.join(sorted(empty, key=stream_sort_key))}")
    return found


def some_keys(keys, n: int = 5) -> str:
    """'s33 100, s33 110, ...' for a log message."""
    keys = sorted(keys, key=lambda k: (stream_sort_key(k[0]), k[1]))
    return ", ".join(f"{s} {c}" for s, c in keys[:n]) + (", ..." if len(keys) > n else "")


def read_configs(stream_dirs: list[str], *, pattern: str, extra_pattern: str,
                 Ns: int, Nt: int, NfNc: float, beta: float = None, workers: int = 1,
                 fmt: str = "densecode", stream_from: str = "file", letter: str = None,
                 cache=None, taken: dict = None, skipped: list = None):
    """
    D-composites of every configuration in stream_dirs → list of (stream, config, {D: value}),
    sorted by stream and config. fmt is "densecode" or "simulateqcd". Configs that fail
    to read are skipped with a warning. With a Cache, configs whose files are unchanged
    since the last run are taken from it, and only the others are read.

    Duplicates are not read: a (stream, config) in taken ({key: where it came from}, the
    configs of earlier sources) or in more than one of stream_dirs (all but the first
    directory, in sorted order) is skipped with a warning and, if given, appended to
    skipped.
    """
    settings = dict(extra_pattern=extra_pattern, Ns=Ns, Nt=Nt, NfNc=NfNc, beta=beta, fmt=fmt)
    taken = taken or {}
    rows, tasks, kept = [], [], set()
    earlier, again = {}, []      # earlier: {where: [key]}; again: keys in two of stream_dirs
    for stream, c, paths in scan_configs(sorted(set(stream_dirs)), pattern, extra_pattern,
                                         stream_from, letter):
        key = (stream, c)
        if key in taken:
            earlier.setdefault(taken[key], []).append(key)
            continue
        if key in kept:
            again.append(key)
            continue
        kept.add(key)
        fp = file_fingerprint(paths)
        D = cache.get(key, fp) if cache is not None else None
        if D is not None:
            rows.append((stream, c, D, None))
        else:
            tasks.append((stream, c, paths, settings, fp))
    ncached = len(rows)
    for where, keys in earlier.items():
        logger.warn(f"{len(keys)} configs also come from {where}; keeping those: {some_keys(keys)}")
    if again:
        logger.warn(f"{len(again)} configs are in more than one directory; keeping the first "
                    f"directory's: {some_keys(again)}")
    if skipped is not None:
        skipped += [k for keys in earlier.values() for k in keys] + again

    results = parallel_function_eval(_config_task, tasks, nproc=workers) if tasks else []
    for stream, cfg, D, nvec, fp, err in results:
        if err is not None:
            logger.warn(f"stream {stream} cfg {cfg} failed: {err}")
            continue
        rows.append((stream, cfg, D, nvec))
        if cache is not None:
            cache.put((stream, cfg), fp, D)

    nvecs = Counter(nvec for _, _, _, nvec in rows if nvec is not None)
    rows = sorted(((s, c, D) for s, c, D, _ in rows), key=lambda r: (stream_sort_key(r[0]), r[1]))
    logger.info(f"{FORMAT_NAMES[fmt]}: {len(rows)} configs from {len({r[0] for r in rows})} streams "
                f"({ncached} unchanged since the last run, {len(rows) - ncached} read)")
    for (n_main, n_extra), count in sorted(nvecs.items(), key=lambda kv: -kv[1]):
        logger.info(f"{count} configs read with {n_main} main + {n_extra} extra D1 noise vectors")
    return rows


FORMAT_NAMES = {"densecode": "DenseCode", "simulateqcd": "SIMULATeQCD"}


def read_formula_txt(path: str) -> OrderedDict:
    """Parse lines like 'A002=D1s2 + D2s'; '#' starts a comment."""
    formulas = OrderedDict()
    with open(path) as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if "=" not in line:
                continue
            k, expr = line.split("=", 1)
            if k.strip():
                formulas[k.strip()] = expr.strip()
    if not formulas:
        raise ValueError(f"No formulas parsed from {path}")
    return formulas


def densecode_A(rows, A_formulas: OrderedDict) -> dict[str, np.ndarray]:
    """A-observables (one array entry per config) from the D-composites of each config."""
    names = rows[0][2].keys()
    D = {n: np.array([r[2][n] for r in rows], dtype=np.float64) for n in names}
    return {k: np.asarray(eval(expr, {"__builtins__": {}}, dict(D, np=np)), dtype=np.float64)
            for k, expr in A_formulas.items()}


# =============================================================================
# Old GMP binary file
# =============================================================================
BINARY_NCOLS = 165
# zero-based column of each A-observable in a binary row (d == u)
BINARY_COLUMNS = OrderedDict([
    ("A200", 4), ("A020", 4), ("A002", 6), ("A110", 12), ("A101", 13), ("A011", 13),
    ("A400", 8), ("A040", 8), ("A004", 10), ("A310", 15), ("A301", 16), ("A031", 16),
    ("A130", 18), ("A103", 19), ("A013", 19), ("A220", 21), ("A202", 22), ("A022", 22),
    ("A112", 24), ("A121", 25), ("A211", 25),
])
_LIMB_BITS = 64
_MPF_LIMBS = 3   # mpf_set_z keeps prec+1 limbs; the default mpf precision is 2 limbs


def _mpf_to_float(expt: int, mag: int, negative: bool) -> float:
    """Value of an mpf built by mpf_set_z(X, Z); X->_mp_exp = expt."""
    if mag == 0:
        return 0.0
    nlimbs = (mag.bit_length() + _LIMB_BITS - 1) // _LIMB_BITS
    if nlimbs > _MPF_LIMBS:
        mag >>= _LIMB_BITS * (nlimbs - _MPF_LIMBS)
        nlimbs = _MPF_LIMBS
    shift = _LIMB_BITS * (expt - nlimbs)
    val = float(mag << shift) if shift >= 0 else mag / (1 << -shift)
    return -val if negative else val


def read_binary(path: str, factor: float) -> dict[str, np.ndarray]:
    """
    A-observables from an old GMP binary file. Each number is stored as a native
    4-byte int exponent (in limbs) followed by the mpz_out_raw mantissa (4-byte
    big-endian signed size, then the magnitude in big-endian bytes). Each row has
    165 numbers. A row whose first entry is zero is skipped, as in the old code.
    All values are multiplied by factor.
    """
    with open(path, "rb") as fh:
        buf = fh.read()
    cols = sorted(set(BINARY_COLUMNS.values()))
    out = {c: [] for c in cols}
    pos, n, nrows = 0, len(buf), 0
    from_bytes = int.from_bytes
    while pos < n:
        row = {}
        for j in range(BINARY_NCOLS):
            expt = from_bytes(buf[pos:pos+4], "little", signed=True)
            size = from_bytes(buf[pos+4:pos+8], "big", signed=True)
            nb = abs(size)
            if pos + 8 + nb > n:
                break
            pos += 8
            if j == 0 or j in out:
                row[j] = _mpf_to_float(expt, from_bytes(buf[pos:pos+nb], "big"), size < 0)
            pos += nb
        else:
            j = BINARY_NCOLS
        if j < BINARY_NCOLS:
            # The old C++ reader also stopped here and kept only the complete rows.
            logger.warn(f"{path}: dropping incomplete last row ({j} of {BINARY_NCOLS} entries)")
            break
        nrows += 1
        if row[0] == 0.0:
            continue
        for c in cols:
            out[c].append(row[c])
    A = {label: factor * np.array(out[c], dtype=np.float64) for label, c in BINARY_COLUMNS.items()}
    logger.info(f"binary: {len(next(iter(A.values())))} configs ({nrows} rows) from {path}")
    return A


# =============================================================================
# Table output
# =============================================================================
def write_table(path: str, keys: list[tuple[str, int]], A: dict[str, np.ndarray]) -> None:
    names = list(A)
    with open(path, "w") as fh:
        fh.write("# stream config " + " ".join(names) + "\n")
        for i, (s, c) in enumerate(keys):
            fh.write(f"{s} {c} " + " ".join(repr(float(A[n][i])) for n in names) + "\n")
    logger.info(f"wrote {len(keys)} configs x {len(names)} A-observables -> {path}")


# =============================================================================
# Sources: one reader per measurement format
# =============================================================================
# Each reader takes the options of one [type] section of the sources file (see
# sources.py), the run parameters and a Cache (or None), and returns (keys, {A-name: array}) with one
# key (stream, config) per row. To support a new format (e.g. SIMULATeQCD), write
# such a reader and add an entry to SOURCE_TYPES with the keys its section takes.

def binary_source(opts: dict, par: dict, cache, taken: dict):
    # Reading the binary takes seconds, so it is not cached. Its keys are row numbers, not
    # configurations, so a clash with an earlier source is an error (see read_all_sources).
    A = read_binary(opts["path"], opts["factor"])
    return [(opts["stream"], i) for i in range(len(A["A002"]))], A


def noise_vector_source(fmt: str):
    """Reader for per-noise-vector output (DenseCode or SIMULATeQCD): D-composites → A."""
    def reader(opts: dict, par: dict, cache, taken: dict):
        skipped = []
        rows = read_configs(opts["dirs"], pattern=opts["pattern"], extra_pattern=opts["extra_pattern"],
                            Ns=par["Ns"], Nt=par["Nt"], NfNc=par["NfNc"], beta=par["beta"],
                            workers=par["workers"], fmt=fmt, stream_from=opts["stream"],
                            letter=opts["stream_letter"], cache=cache, taken=taken, skipped=skipped)
        if not rows:
            if skipped:
                logger.warn("no configurations that earlier sources do not already have")
                return [], None
            raise ValueError("no configurations could be read")
        return [(s, c) for s, c, _ in rows], densecode_A(rows, read_formula_txt(A_FORMULAS))
    return reader


def one_letter(val: str, _base: str) -> str:
    if len(val) != 1 or not val.isalpha():
        raise ValueError(f"expected a single letter, got {val!r}")
    return val


NOISE_VECTOR_KEYS = {
    "dirs":          Key(dir_globs),          # stream directories (globs allowed)
    "pattern":       Key(string),             # files with D1..D4
    "extra_pattern": Key(string),             # D1-only files
    # stream name from the file names (..._<stream>.<config>) or the directory name
    "stream":        Key(choice("file", "dir"), required=False, default="file"),
    # letter put before stream names of digits only (files ..._33.100 of stream s33)
    "stream_letter": Key(one_letter, required=False, default=None),
}


SOURCE_TYPES = {
    "binary": (binary_source, {
        "path":   Key(one_path),
        # 4/3 undoes the Nc*Nf = 3/4 factor already included in the old binary files
        "factor": Key(number, required=False, default=4/3),
        # the binary has no stream or configuration numbers: rows get (stream, row index)
        "stream": Key(string, required=False, default="oldbin"),
    }),
    "densecode":   (noise_vector_source("densecode"), NOISE_VECTOR_KEYS),
    "simulateqcd": (noise_vector_source("simulateqcd"), NOISE_VECTOR_KEYS),
}


def read_all_sources(sources, par: dict, cache=None):
    """
    Rows of every source, in file order → (keys, {A: array}). A configuration that a
    DenseCode or SIMULATeQCD source shares with an earlier source is taken from the
    earlier one, with a warning. Any other repeated key (e.g. two binaries with the same
    stream name, whose keys are row numbers) is an error.
    """
    tables, taken = [], {}      # taken: {key: where it came from}
    for src in sources:
        where = f"[{src.label}] ({src.where})"
        logger.info(f"reading {where}")
        reader = SOURCE_TYPES[src.type][0]
        try:
            keys, A = reader(src.opts, par, cache, taken)
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from None
        for k in keys:
            if k in taken:
                raise ValueError(f"stream {k[0]} config {k[1]} comes from both {taken[k]} and {where}")
        taken.update(dict.fromkeys(keys, where))
        if keys:
            tables.append((src, keys, A))

    # Keep the A-observables present in every source, in the order of the first source
    names = [n for n in tables[0][2] if all(n in A for _, _, A in tables)]
    for src, _, A in tables:
        dropped = [n for n in A if n not in names]
        if dropped:
            logger.warn(f"[{src.label}]: dropping A-observables missing from another source: {dropped}")
    keys = [k for _, ks, _ in tables for k in ks]
    A = {n: np.concatenate([A[n] for _, _, A in tables]) for n in names}
    return keys, A


def cache_path(table: str) -> str:
    """Cache file kept next to the table: table_b7054.txt -> table_b7054.cache.json."""
    return os.path.splitext(table)[0] + ".cache.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build a table of A-observables per configuration "
                                             "from the measurements listed in a sources file.")
    ap.add_argument("sources", help="sources file listing where the measurements are (see sources.py)")
    ap.add_argument("--out", required=True, help="output table")
    add_param_argument(ap)
    ap.add_argument("--rebuild", action="store_true",
                    help="ignore the cache of D-composites from earlier runs and read every config")
    args = ap.parse_args(argv)

    schema = {t: keys for t, (_, keys) in SOURCE_TYPES.items()}
    try:
        sources = read_sources(args.sources, schema)
        par = read_params(args.param)
        logger.info(f"parameters from {args.param}: Ns={par['Ns']} Nt={par['Nt']} "
                    f"Nc={par['Nc']} rooting={par['rooting']} workers={par['workers']}")
        cache = Cache(cache_path(args.out), par, rebuild=args.rebuild)
        try:
            keys, A = read_all_sources(sources, par, cache)
        finally:
            cache.save()      # keep what was read, even if a later source fails
    except ValueError as e:
        logger.TBError(e)
    write_table(args.out, keys, A)


if __name__ == "__main__":
    main()
