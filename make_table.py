#!/usr/bin/env python3
#
# make_table.py
#
# J. Goswami, C. Schmidt, D. Clarke
#
# Step 1 of the analysis. Reads per-configuration measurements from
#   - DenseCode text output (dens* files per stream), and/or
#   - an old-style GMP binary file (e.g. dens10.bin),
# and writes one table with one row per configuration and one column per
# A-observable (A002, A011, ..., A400). cumulants.py turns that table into
# cumulants.
#
# For DenseCode output, the D-composites of each configuration are built from
# the noise vectors with unbiased U-statistics, then converted to A-observables
# using formulas/formula.txt.
#
# Usage:
#   python3 make_table.py --densecode STREAMDIR [STREAMDIR ...] --out table.txt [--param FILE]
#   python3 make_table.py --binary dens10.bin --out table.txt
#   python3 make_table.py --binary dens10.bin --densecode _s* ... --out table.txt   (combined)
#
# Ns, Nt, Nc, rooting and workers come from AnalyzeDense.param, or from the file given
# with --param (see paramfile.py). They are only needed with --densecode.
#

import os
import re
import glob
import fnmatch
import argparse
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from paramfile import read_params, add_param_argument

VERSION = "DOBS_JSONL_v2_unbiased_pools_2026-03-04_softExtra"
HERE = os.path.dirname(os.path.abspath(__file__))
A_FORMULAS = os.path.join(HERE, "formulas", "formula.txt")


# =============================================================================
# DenseCode text output
# =============================================================================
DENS_NAME = re.compile(r'.*?(?:_(?P<stream_num>\d+)|(?P<stream>[A-Za-z]))\.(?P<config>\d+)(?:\.d)?\Z')


def parse_stream_config(fname: str) -> tuple[str, int]:
    m = DENS_NAME.match(os.path.basename(fname))
    if not m:
        raise ValueError(f"Unrecognized dens filename: {os.path.basename(fname)}")
    return m.group('stream_num') or m.group('stream'), int(m.group('config'))


def stream_sort_key(s: str):
    return (0, s) if not s.isdigit() else (1, int(s))


def read_txt_to_df(path: str) -> pd.DataFrame:
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            raise ValueError("empty file")
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) != b"\n":
            raise ValueError("does not end with a newline (truncated write?)")
    df = pd.read_csv(
        path, header=None, sep=r'\s+', usecols=[0, 1, 2, 3, 4],
        names=['opid', 'randNo', 'quark_mass', 'Re', 'Im'],
        dtype={'opid': 'int16', 'randNo': 'int32', 'quark_mass': 'float64', 'Re': 'float64', 'Im': 'float64'},
        engine='c', memory_map=True, na_filter=False
    )
    for col in ('quark_mass', 'Re', 'Im'):
        if not np.isfinite(df[col].to_numpy()).all():
            raise ValueError(f"NaN/Inf in {col}")
    if (df['opid'] <= 0).any():
        raise ValueError("invalid opid")
    return df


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


def read_config(paths: list[str], extra_pattern: str) -> dict[str, np.ndarray]:
    """
    Read all files of one configuration and return the per-noise-vector arrays R.
    Files matching extra_pattern are D1-only files (independent noise vectors); only
    their opid 2 rows are used. Exactly one other file (the main file) must be present;
    it gives all operators on a shared set of noise vectors.
    """
    main, extras = [], []
    for pth in paths:
        is_extra = fnmatch.fnmatch(os.path.basename(pth), extra_pattern)
        try:
            df = read_txt_to_df(pth)
            check_complete(df, EXTRA_OPIDS if is_extra else MAIN_OPIDS)
        except ValueError as e:
            raise ValueError(f"{os.path.basename(pth)}: {e}") from None
        (extras if is_extra else main).append(df)
    if len(main) != 1:
        raise ValueError(f"expected exactly one main file, found {len(main)}")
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
    sizes = [a.size for a in A]
    if len(set(sizes)) != 1:
        raise ValueError(f"_u_stat_mix requires equal-length aligned arrays, got sizes={sizes}")
    n = sizes[0]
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


def _config_task(task):
    stream, cfg, paths, s = task
    try:
        R = read_config(paths, s['extra_pattern'])
        comps = compute_composites({(stream, cfg): R}, s['Ns'], s['Nt'], s['NfNc'])
        nvec = (len(R['r1_ll_sh']), len(R['r1_ll_ind']))
        return stream, cfg, {name: float(m[(stream, cfg)]) for name, m in comps.items()}, nvec, None
    except Exception as e:
        return stream, cfg, None, None, f"{type(e).__name__}: {e}"


def read_densecode(stream_dirs: list[str], *, pattern: str, extra_pattern: str,
                   Ns: float, Nt: float, NfNc: float, workers: int = 1):
    """
    D-composites of every configuration in stream_dirs → list of (stream, config, {D: value}),
    sorted by stream and config. Configs that fail to read are skipped with a warning.
    """
    settings = dict(extra_pattern=extra_pattern, Ns=Ns, Nt=Nt, NfNc=NfNc)
    tasks = []
    for d in sorted(set(stream_dirs)):
        by_cfg = {}
        for pat in (pattern, extra_pattern):
            for p in glob.glob(os.path.join(d, pat)):
                try:
                    _, c = parse_stream_config(p)
                except ValueError:
                    continue
                by_cfg.setdefault(c, set()).add(p)
        if not by_cfg:
            print(f"[WARN] no files in {d}")
            continue
        first = sorted(by_cfg[min(by_cfg)])[0]
        stream, _ = parse_stream_config(first)
        for c in sorted(by_cfg):
            tasks.append((stream, c, sorted(by_cfg[c]), settings))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_config_task, tasks, chunksize=4))
    else:
        results = [_config_task(t) for t in tasks]

    rows, seen, nvecs = [], set(), Counter()
    for stream, cfg, D, nvec, err in results:
        if err is not None:
            print(f"[WARN] stream {stream} cfg {cfg} failed: {err}")
            continue
        if (stream, cfg) in seen:
            raise ValueError(f"stream {stream} cfg {cfg} found in more than one directory")
        seen.add((stream, cfg))
        nvecs[nvec] += 1
        rows.append((stream, cfg, D))
    rows.sort(key=lambda r: (stream_sort_key(r[0]), r[1]))
    print(f"[INFO] DenseCode: {len(rows)} configs from {len(set(stream_dirs))} stream directories")
    for (n_main, n_extra), count in sorted(nvecs.items(), key=lambda kv: -kv[1]):
        print(f"[INFO]   {count} configs with {n_main} main + {n_extra} extra D1 noise vectors")
    return rows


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
            print(f"[WARN] {path}: dropping incomplete last row ({j} of {BINARY_NCOLS} entries)")
            break
        nrows += 1
        if row[0] == 0.0:
            continue
        for c in cols:
            out[c].append(row[c])
    A = {label: factor * np.array(out[c], dtype=np.float64) for label, c in BINARY_COLUMNS.items()}
    print(f"[INFO] binary: {len(next(iter(A.values())))} configs ({nrows} rows) from {path}")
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
    print(f"[DONE] wrote {len(keys)} configs x {len(names)} A-observables -> {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build a table of A-observables per configuration "
                                             "from DenseCode output and/or an old GMP binary file.")
    ap.add_argument("--out", required=True, help="output table")
    ap.add_argument("--densecode", nargs="+", metavar="STREAMDIR", help="DenseCode stream directories")
    ap.add_argument("--pattern", default="densl*.*", help="DenseCode files with D1..D4 (default densl*.*)")
    ap.add_argument("--extra-pattern", default="d1_densl*.*", help="DenseCode D1-only files (default d1_densl*.*)")
    add_param_argument(ap)
    ap.add_argument("--binary", help="old GMP binary file, e.g. dens10.bin")
    ap.add_argument("--binary-factor", type=float, default=4/3,
                    help="factor applied to binary A values (default 4/3 undoes the Nc*Nf=3/4 "
                         "factor already included in those files)")
    args = ap.parse_args(argv)

    if not args.densecode and not args.binary:
        ap.error("give --densecode and/or --binary")

    tables = []   # (keys, A); binary rows come first
    if args.binary:
        A = read_binary(args.binary, args.binary_factor)
        tables.append(([("oldbin", i) for i in range(len(A["A002"]))], A))
    if args.densecode:
        par = read_params(args.param)
        print(f"[INFO] parameters from {args.param}: Ns={par['Ns']} Nt={par['Nt']} "
              f"Nc={par['Nc']} rooting={par['rooting']} workers={par['workers']}")
        rows = read_densecode(args.densecode, pattern=args.pattern, extra_pattern=args.extra_pattern,
                              Ns=par['Ns'], Nt=par['Nt'], NfNc=par['NfNc'], workers=par['workers'])
        if not rows:
            raise SystemExit("No DenseCode configurations could be read.")
        tables.append(([(s, c) for s, c, _ in rows], densecode_A(rows, read_formula_txt(A_FORMULAS))))

    # Keep the A-observables present in every source, in the order of the first source
    names = [n for n in tables[0][1] if all(n in A for _, A in tables)]
    for _, A in tables:
        dropped = [n for n in A if n not in names]
        if dropped:
            print(f"[WARN] dropping A-observables missing from another source: {dropped}")
    keys = [k for ks, _ in tables for k in ks]
    A = {n: np.concatenate([A[n] for _, A in tables]) for n in names}
    write_table(args.out, keys, A)


if __name__ == "__main__":
    main()
