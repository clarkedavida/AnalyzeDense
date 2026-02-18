# 
# dataanalysis_fast.py                                                               
# 
# J. Goswami 
# 

import os, re, glob, argparse, pickle
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import List

from DenseObs import Nc, Nf
import latqcdtools.base.logger as logger

logger.warn("only works for mu=0")

# ---------- unbiased helpers ----------
def _mean_arr(a: np.ndarray) -> float:
    return float(np.mean(a)) if a.size else np.nan

def Obsmean(obj):
    if isinstance(obj, dict):
        return {key: _mean_arr(arr) for key, arr in obj.items()}
    return _mean_arr(np.asarray(obj))

def _u_stat_single_power(a: np.ndarray, k: int) -> float:
    n = a.size
    if k == 1: return _mean_arr(a)
    if n < k:  return np.nan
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
        den = n*(n-1)*(n-2)*(n-3)
        return num / den
    raise ValueError("k must be 1..4")

def _u_stat_mix(arrs: List[np.ndarray]) -> float:
    k = len(arrs)
    n = min(a.size for a in arrs)
    if k == 1: return _u_stat_single_power(arrs[0][:n], 1)
    if n < k:  return np.nan
    A = [a[:n] for a in arrs]
    s = [float(np.sum(x)) for x in A]
    def S2(i,j): return float(np.sum(A[i]*A[j]))
    def S3(i,j,k): return float(np.sum(A[i]*A[j]*A[k]))
    def S4(i,j,k,l): return float(np.sum(A[i]*A[j]*A[k]*A[l]))
    if k == 2: return (s[0]*s[1] - S2(0,1)) / (n*(n-1))
    if k == 3:
        num = (s[0]*s[1]*s[2] - (S2(0,1)*s[2] + S2(0,2)*s[1] + S2(1,2)*s[0]) + 2*S3(0,1,2))
        return num / (n*(n-1)*(n-2))
    if k == 4:
        S12,S13,S14 = S2(0,1),S2(0,2),S2(0,3)
        S23,S24,S34 = S2(1,2),S2(1,3),S2(2,3)
        S123,S124,S134,S234 = S3(0,1,2),S3(0,1,3),S3(0,2,3),S3(1,2,3)
        S1234 = S4(0,1,2,3)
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
        keys = set(objs[0].keys())
        for o in objs[1:]:
            keys &= set(o.keys())
        out = {}
        for k in sorted(keys):
            arrs = [np.asarray(o[k]) for o in objs]
            out[k] = (_u_stat_single_power(arrs[0], power_or_one)
                      if len(arrs) == 1 else _u_stat_mix(arrs))
        return out
    arrs = [np.asarray(o) for o in objs]
    return _u_stat_single_power(arrs[0], power_or_one) if len(arrs)==1 else _u_stat_mix(arrs)

# ---------- parsing ----------
DENS_NAME = re.compile(r'''
    .*?
    (?:_(?P<stream_num>\d+)|(?P<stream>[A-Za-z]))   # _14 or a
    \.(?P<config>\d+)                                # .2730
    (?:\.d)?\Z                                       # optional .d
''', re.VERBOSE)

def parse_stream_config(fname: str):
    b = os.path.basename(fname)
    m = DENS_NAME.match(b)
    if not m:
        raise ValueError(f"Unrecognized dens filename: {b}")
    stream = m.group('stream_num') or m.group('stream')  # keep as string
    return stream, int(m.group('config'))

def stream_sort_key(s: str):
    # letters first; then numeric by value
    return (0, s) if not s.isdigit() else (1, int(s))

def _list_candidates(dirs, pattern):
    metas = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, pattern)):
            try:
                s, c = parse_stream_config(p)
                metas.append((p, s, c))
            except Exception:
                pass
    metas.sort(key=lambda t: (stream_sort_key(t[1]), t[2]))
    return metas

# ---------- strict reader ----------
def read_txt_to_df(path: str, required_lines: int | None = None, csv_engine: str = 'c') -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        sep=r'\s+',
        usecols=[0,1,2,3,4],
        names=['opid','randNo','quark_mass','Re','Im'],
        dtype={'opid':'int16','randNo':'int32','quark_mass':'float64','Re':'float64','Im':'float64'},
        engine=csv_engine,
        memory_map=True,
        na_filter=False,      # strict: '' -> hard error
    )
    if required_lines is not None and len(df) != required_lines:
        raise ValueError(f"line-count {len(df)} != {required_lines}")
    # strict numeric sanity
    for col in ('quark_mass','Re','Im'):
        if not np.isfinite(df[col].to_numpy()).all():
            raise ValueError(f"NaN/Inf in {col}")
    if (df['opid'] <= 0).any():
        raise ValueError("invalid opid")

    stream, config = parse_stream_config(path)
    df.insert(0, 'stream', stream)
    df.insert(1, 'config', np.int32(config))
    return df

# ---------- parallel read ----------
def parallel_read(paths, required_lines=None, max_workers=None, csv_engine='c', use_processes=False):
    if not paths: return pd.DataFrame()
    workers = max_workers or min(32, os.cpu_count() or 8)
    Exec = ThreadPoolExecutor if not use_processes else ProcessPoolExecutor
    frames = []
    with Exec(max_workers=workers) as ex:
        futs = {ex.submit(read_txt_to_df, p, required_lines, csv_engine): p for p in paths}
        for f in as_completed(futs):
            p = futs[f]
            try:
                frames.append(f.result())
            except Exception as e:
                logger.warn(f"Skipping {os.path.basename(p)}: {e}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

# ---------- load helpers ----------
def load_from_dirs(dirs, pattern="densl*.*", required_lines=12000,
                   csv_engine='c', workers=None, use_processes=False):
    metas = _list_candidates(dirs, pattern)  # sorted before reading
    paths = [p for p,_,_ in metas]
    return parallel_read(paths, required_lines=required_lines,
                         max_workers=workers, csv_engine=csv_engine,
                         use_processes=use_processes)

def restrict_extra_to_main(df_main: pd.DataFrame, df_extra: pd.DataFrame, verbose=True) -> pd.DataFrame:
    if df_extra.empty or df_main.empty:
        if verbose and df_extra.empty:
            logger.info("No extra rows to restrict.")
        return df_extra
    keys = df_main[['stream','config']].drop_duplicates()
    before = len(df_extra)
    df_extra_restricted = df_extra.merge(keys, on=['stream','config'], how='inner')
    after = len(df_extra_restricted)
    if verbose:
        kept_pairs = df_extra_restricted[['stream','config']].drop_duplicates()
        logger.info(f"Extra rows restricted by main pairs: {before} → {after} rows; "
              f"{len(kept_pairs)} (stream,config) kept.")
    return df_extra_restricted

def dedup_collisions(df: pd.DataFrame, verbose=True) -> pd.DataFrame:
    if df.empty: return df
    before = len(df)
    r1 = df['opid'] == 2
    keep_r1 = df.loc[r1]
    others = (df.loc[~r1]
                .sort_values(["stream","config","opid","quark_mass","randNo","Re","Im"])
                .drop_duplicates(subset=["stream","config","opid","quark_mass","randNo","Re","Im"],
                                 keep="first"))
    df2 = pd.concat([keep_r1, others], ignore_index=True)
    after = len(df2)
    if verbose and after < before:
        logger.info(f"Deduplicated non-r1 rows: {before - after} removed.")
    return df2

def load_main_plus_extra(main_dirs, main_pattern, main_lines,
                         extra_dirs, extra_pattern, extra_lines,
                         verbose=True, workers=None, csv_engine='c'):
    # main
    df_main  = load_from_dirs(main_dirs,  main_pattern,  main_lines,
                              csv_engine=csv_engine, workers=workers, use_processes=False)
    if verbose:
        logger.info(f"Main rows: {len(df_main)} from '{main_pattern}' ({main_lines} lines each).")

    if df_main.empty:
        if verbose:
            logger.info("Main is empty; skipping extras to avoid incomplete pairs.")
        return pd.DataFrame()

    # prefilter extras by filename only (fast)
    if extra_dirs is None:
        extra_dirs = main_dirs
    main_pairs = set(map(tuple, df_main[['stream','config']].drop_duplicates().to_records(index=False)))
    extra_metas = _list_candidates(extra_dirs, extra_pattern)
    extra_paths = [p for p,s,c in extra_metas if (s, c) in main_pairs]
    if verbose:
        logger.info(f"Extra candidates: {len(extra_metas)}; reading {len(extra_paths)} that match main.")

    df_extra = parallel_read(extra_paths, required_lines=extra_lines,
                             max_workers=workers, csv_engine=csv_engine, use_processes=False)

    if df_extra.empty:
        return df_main

    # merge + safety + dedup
    df_extra = restrict_extra_to_main(df_main, df_extra, verbose=verbose)
    df = pd.concat([df_main, df_extra], ignore_index=True)
    df = dedup_collisions(df, verbose=verbose)

    if verbose:
        pairs = df[['stream','config']].drop_duplicates()
        logger.info(f"Combined dataset: {len(df)} rows, {len(pairs)} unique (stream,config).")
    return df

# ---------- operator mapping ----------
BASE_TO_OPID = {
    'r1': 2, 'r2': 3, 'r11': 12, 'r21': 13, 'r22': 18,
    'r111': 62, 'r211': 63, 'r1111': 312,
}
OPS = [
    ('r1_ll','Im'),   ('r1_ss','Im'),
    ('r2_ll','Re'),   ('r2_ss','Re'),
    ('r11_ll','Re'),  ('r11_ss','Re'),
    ('r21_ll','Im'),  ('r21_ss','Im'),
    ('r22_ll','Re'),  ('r22_ss','Re'),
    ('r111_ll','Im'), ('r111_ss','Im'),
    ('r211_ll','Re'), ('r211_ss','Re'),
    ('r1111_ll','Re'),('r1111_ss','Re'),
]
TERMS_TO_COPY = {'r21_ll':'r12_ll','r21_ss':'r12_ss','r211_ll':'r112_ll','r211_ss':'r112_ss'}

def base_of(term: str) -> str: return term.split('_')[0]
def mass_tag_of(term: str) -> str: return 'ml' if term.endswith('_ll') else ('ms' if term.endswith('_ss') else None)

def discover_masses_for_opid(conf_df: pd.DataFrame, opid: int, round_dp: int = 12):
    vals = conf_df.loc[conf_df['opid'] == opid, 'quark_mass'].to_numpy()
    if vals.size == 0: raise ValueError(f"No rows for opid={opid} for this (stream,config)")
    uniq = np.unique(np.round(vals, round_dp))
    if uniq.size < 2: return float(uniq[0]), float(uniq[0])
    return float(np.min(uniq)), float(np.max(uniq))

def select_series(conf_df: pd.DataFrame, opid: int, mass_tag: str, col: str, mass_atol: float = 1e-12) -> np.ndarray:
    ml, ms = discover_masses_for_opid(conf_df, opid)
    target = ml if mass_tag == 'ml' else ms
    sub = conf_df[(conf_df['opid']==opid) & (np.isclose(conf_df['quark_mass'], target, rtol=0.0, atol=mass_atol))][['randNo', col]]
    if sub.empty: raise ValueError("Empty selection for requested opid/mass_tag")
    return sub.sort_values('randNo')[col].to_numpy()

# ---------- build base and D-ops ----------
def build_results(df: pd.DataFrame):
    pairs = df[['stream','config']].drop_duplicates().sort_values(['stream','config']).to_records(index=False)
    results = {}
    for stream, conf in pairs:
        conf_df = df[(df['stream']==stream) & (df['config']==conf)]
        conf_results = {}
        for term, col in OPS:
            base = base_of(term); tag = mass_tag_of(term)
            if tag is None: raise ValueError(f"Bad term: {term}")
            if base not in BASE_TO_OPID: raise KeyError(f"No opid for base '{base}'")
            conf_results[term] = select_series(conf_df, BASE_TO_OPID[base], tag, col)
        for old_term, new_term in TERMS_TO_COPY.items():
            if old_term in conf_results:
                conf_results[new_term] = conf_results[old_term]
        results[(stream, int(conf))] = conf_results
    return results

def build_Dops(results: dict):
    D1uops, D1dops, D1sops = {}, {}, {}
    D2uops, D2dops, D2sops = {}, {}, {}
    D3uops, D3dops, D3sops = {}, {}, {}
    D4uops, D4dops, D4sops = {}, {}, {}

    rng = np.random.default_rng(12345)
    def shuffle_slice(arr, n):
        idx = rng.permutation(arr.size)
        take = min(n, arr.size)
        out = arr[idx[:take]]
        if n > arr.size:
            out = np.concatenate([out, arr[idx[:(n - arr.size)]]])
        return out

    required = ['r1_ll','r1_ss','r2_ll','r2_ss','r11_ll','r11_ss','r22_ll','r22_ss',
                'r12_ll','r12_ss','r111_ll','r111_ss','r112_ll','r112_ss','r1111_ll','r1111_ss']

    for key, R in results.items():
        missing = [k for k in required if k not in R]
        if missing: raise KeyError(f"Missing terms for {key}: {missing}")
        nrlen = R['r2_ll'].size

        D1uops[key] = R['r1_ll'];                    D1dops[key] = D1uops[key];     D1sops[key] = R['r1_ss']
        D2uops[key] = R['r2_ll'] - R['r11_ll'];      D2dops[key] = D2uops[key];     D2sops[key] = R['r2_ss'] - R['r11_ss']
        D3uops[key] = shuffle_slice(R['r1_ll'], nrlen) - 3*R['r12_ll'] + 2*R['r111_ll']
        D3dops[key] = D3uops[key]
        D3sops[key] = shuffle_slice(R['r1_ss'], nrlen) - 3*R['r12_ss'] + 2*R['r111_ss']
        D4uops[key] = R['r2_ll'] - 4*R['r11_ll'] - 3*R['r22_ll'] + 12*R['r112_ll'] - 6*R['r1111_ll']
        D4dops[key] = D4uops[key]
        D4sops[key] = R['r2_ss'] - 4*R['r11_ss'] - 3*R['r22_ss'] + 12*R['r112_ss'] - 6*R['r1111_ss']

    return {
        'D1uops': D1uops, 'D1dops': D1dops, 'D1sops': D1sops,
        'D2uops': D2uops, 'D2dops': D2dops, 'D2sops': D2sops,
        'D3uops': D3uops, 'D3dops': D3dops, 'D3sops': D3sops,
        'D4uops': D4uops, 'D4dops': D4dops, 'D4sops': D4sops,
    }

# ---------- dict algebra ----------
def dmul(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) & set(b)
        return {k: float(a[k]) * float(b[k]) for k in keys}
    if isinstance(a, dict):
        s = float(b); return {k: float(v) * s for k, v in a.items()}
    if isinstance(b, dict):
        s = float(a); return {k: s * float(v) for k, v in b.items()}
    return float(a) * float(b)

def dadd(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) & set(b)
        return {k: float(a[k]) + float(b[k]) for k in keys}
    if isinstance(a, dict):
        s = float(b); return {k: float(v) + s for k, v in a.items()}
    if isinstance(b, dict):
        s = float(a); return {k: s + float(v) for k, v in b.items()}
    return float(a) + float(b)

def dsub(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) & set(b)
        return {k: float(a[k]) - float(b[k]) for k in keys}
    if isinstance(a, dict):
        s = float(b); return {k: float(v) - s for k, v in a.items()}
    if isinstance(b, dict):
        s = float(a); return {k: s - float(v) for k, v in b.items()}
    return float(a) - float(b)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Save ALL composite D-observables per (stream, config). (strict-fast)")
    ap.add_argument("dirs", nargs="+", help="One or more directories with dens files (use shell glob like _s*)")
    ap.add_argument("--pattern", default="dens1*.*", help="Glob inside each directory")
    ap.add_argument("--required-lines", type=int, default=12000, help="Strict line count; file skipped if mismatched")
    ap.add_argument("--outpickle", required=True, help="Output pickle path")
    ap.add_argument("--Ns", type=float, default=64.0)
    ap.add_argument("--Nt", type=float, default=16.0)
    ap.add_argument("--extra-pattern", default="dens2*.*", help="Glob for extra files with only r1 measurements")
    ap.add_argument("--extra-required-lines", type=int, default=6000, help="Strict line count for extra files")
    ap.add_argument("--extra-dirs", nargs="*", default=None, help="Dirs for extra files; defaults to the same as 'dirs'")
    ap.add_argument("--workers", type=int, default=None, help="Max parallel readers (default=min(32,ncpu))")
    args = ap.parse_args()

    logger.info("Loading...")
    df = load_main_plus_extra(
        main_dirs=args.dirs,
        main_pattern=args.pattern,
        main_lines=args.required_lines,
        extra_dirs=args.extra_dirs,
        extra_pattern=args.extra_pattern,
        extra_lines=args.extra_required_lines,
        verbose=True,
        workers=args.workers,
        csv_engine='c'
    )
    if df.empty:
        logger.warn("No valid data found at all.")
        return

    # Build base arrays per (stream, config) then Dops
    base = build_results(df)
    Dops = build_Dops(base)

    D1uops, D1dops, D1sops = Dops['D1uops'], Dops['D1dops'], Dops['D1sops']
    D2uops, D2dops, D2sops = Dops['D2uops'], Dops['D2dops'], Dops['D2sops']
    D3uops, D3dops, D3sops = Dops['D3uops'], Dops['D3dops'], Dops['D3sops']
    D4uops, D4dops, D4sops = Dops['D4uops'], Dops['D4dops'], Dops['D4sops']

    VNfNc = args.Ns**3 * args.Nt * Nf * Nc 

    # ===== 2nd order =====
    D1s2  = dmul(-(VNfNc),        ObsunbProduct((D1sops,), 2))
    D2s   = Obsmean(D2sops)
    D11us = dmul(-(VNfNc),        ObsunbProduct((D1uops, D1sops), 1))
    D11ds = D11us
    D11su = D11us
    D11ud = dmul(-(VNfNc),        ObsunbProduct((D1uops,), 2))
    D1u2  = D11ud
    D2u   = Obsmean(D2uops)
    D1d2  = D11ud
    D2d   = D2u

    # ===== 4th order =====
    D1s4     = dmul((VNfNc)**3,  ObsunbProduct((D1sops,), 4))
    D1s2D2s  = dmul(-(VNfNc)**2, dmul(Obsmean(D2sops), ObsunbProduct((D1sops,), 2)))
    D1sD3s   = dmul(-(VNfNc),    ObsunbProduct((D1sops, D3sops), 1))
    D2s2     = dmul((VNfNc),     ObsunbProduct((D2sops,), 2))
    D4s      = Obsmean(D4sops)

    D1dD1s3  = dmul((VNfNc)**3,  ObsunbProduct((D1sops, D1sops, D1sops, D1uops), 1))
    D1dD1sD2s= dmul(-(VNfNc)**2, dmul(Obsmean(D2sops), ObsunbProduct((D1uops, D1sops), 1)))
    D1dD3s   = dmul(-(VNfNc),    ObsunbProduct((D1dops, D3sops), 1))

    D1s3D1u  = D1dD1s3
    D1sD1uD2s= D1dD1sD2s
    D1uD3s   = D1dD3s

    D1d2D1s2 = dmul((VNfNc)**3,  ObsunbProduct((D1uops, D1uops, D1sops, D1sops), 1))
    D1d2D2s  = dmul(-(VNfNc)**2, dmul(Obsmean(D2sops), ObsunbProduct((D1uops,), 2)))
    D1s2D2d  = dmul(-(VNfNc)**2, dmul(Obsmean(D2uops), ObsunbProduct((D1sops,), 2)))
    D2dD2s   = dmul((VNfNc),     ObsunbProduct((D2dops, D2sops), 1))

    D1s2D1u2 = D1d2D1s2
    D1s2D2u  = D1s2D2d
    D1u2D2s  = D1d2D2s
    D2sD2u   = D2dD2s

    D1d3D1s  = dmul((VNfNc)**3,  ObsunbProduct((D1uops, D1uops, D1uops, D1sops), 1))
    D1dD1sD2d= dmul(-(VNfNc)**2, dmul(Obsmean(D2uops), ObsunbProduct((D1uops, D1sops), 1)))
    D1sD3d   = dmul(-(VNfNc),    dmul(Obsmean(D1sops), Obsmean(D3dops)))

    D1sD1u3  = D1d3D1s
    D1sD1uD2u= D1dD1sD2d
    D1sD3u   = D1sD3d

    D1d4     = dmul((VNfNc)**3,  ObsunbProduct((D1uops,), 4))
    D1d2D2d  = dmul(-(VNfNc)**2, dmul(Obsmean(D2uops), ObsunbProduct((D1uops, D1uops), 1)))
    D1dD3d   = dmul(-(VNfNc),    ObsunbProduct((D1dops, D3dops), 1))
    D2d2     = dmul((VNfNc),     ObsunbProduct((D2uops,), 2))
    D4d      = Obsmean(D4uops)

    D1u4     = D1d4
    D1u2D2u  = D1d2D2d
    D1uD3u   = D1dD3d
    D2u2     = D2d2
    D4u      = D4d

    D1dD1s2D1u = dmul((VNfNc)**3,  ObsunbProduct((D1sops, D1uops, D1sops, D1uops), 1))
    D1dD1uD2s  = dmul(-(VNfNc)**2, dmul(Obsmean(D2sops), ObsunbProduct((D1dops, D1uops), 1)))

    D1d2D1sD1u = dmul((VNfNc)**3,  ObsunbProduct((D1uops, D1uops, D1uops, D1sops), 1))
    D1sD1uD2d  = dmul(-(VNfNc)**2, dmul(Obsmean(D2uops), ObsunbProduct((D1sops, D1uops), 1)))

    D1dD1sD1u2 = D1d2D1sD1u
    D1dD1sD2u  = D1sD1uD2d

    D1d3D1u    = D1d4
    D1dD1u3    = D1d4
    D1dD1uD2d  = D1d2D2d
    D1dD1uD2u  = D1d2D2d
    D1uD3d     = dmul(-(VNfNc),    ObsunbProduct((D1dops, D3dops), 1))

    D1d2D1u2   = D1d4
    D1d2D2u    = D1u2D2u
    D1u2D2d    = D1d2D2u
    D2dD2u     = D2d2

    D1sD1u3    = D1d4
    D1sD1uD2u  = D1dD1uD2d
    D1dD3u     = D1uD3d

    composites = {
        'D1s2': D1s2, 'D2s': D2s, 'D1sD3s': D1sD3s, 'D1s4': D1s4, 'D1s2D2s': D1s2D2s, 'D2s2': D2s2, 'D4s': D4s,
        'D11ds': D11ds, 'D1dD1s3': D1dD1s3, 'D1dD1sD2s': D1dD1sD2s, 'D1dD3s': D1dD3s,
        'D11us': D11us, 'D11ud': D11ud, 'D1u2': D1u2, 'D2u': D2u, 'D1d2': D1d2, 'D2d': D2d,
        'D1d2D1s2': D1d2D1s2, 'D1d2D2s': D1d2D2s, 'D1s2D2d': D1s2D2d, 'D2dD2s': D2dD2s,
        'D1d3D1s': D1d3D1s, 'D1dD1sD2d': D1dD1sD2d, 'D1sD3d': D1sD3d,
        'D1d4': D1d4, 'D1d2D2d': D1d2D2d, 'D1dD3d': D1dD3d, 'D2d2': D2d2, 'D4d': D4d,
        'D1u4': D1u4, 'D1u2D2u': D1u2D2u, 'D1uD3u': D1uD3u, 'D2u2': D2u2, 'D4u': D4u,
        'D1dD1s2D1u': D1dD1s2D1u, 'D1dD1uD2s': D1dD1uD2s, 'D1d2D1sD1u': D1d2D1sD1u,
        'D1sD1uD2d': D1sD1uD2d, 'D1dD1sD1u2': D1dD1sD1u2, 'D1dD1sD2u': D1dD1sD2u,
        'D1d3D1u': D1d3D1u, 'D1dD1u3': D1dD1u3, 'D1dD1uD2d': D1dD1uD2d, 'D1dD1uD2u': D1dD1uD2u,
        'D1uD3d': D1uD3d, 'D1d2D1u2': D1d2D1u2, 'D1d2D2u': D1d2D2u, 'D1u2D2d': D1u2D2d,
        'D2dD2u': D2dD2u, 'D1sD1u3': D1sD1u3, 'D1sD1uD2u': D1sD1uD2u, 'D1sD3u': D1sD3u,
        'D1s3D1u': D1s3D1u, 'D1sD1uD2s': D1sD1uD2s,'D1dD3u': D1dD3u,'D1uD3s': D1uD3s,'D1s2D1u2': D1s2D1u2,'D1s2D2u': D1s2D2u,'D1u2D2d': D1u2D2d,'D2dD2u': D2dD2u,'D1u2D2s': D1u2D2s,'D2sD2u': D2sD2u,
    }

    pairs = sorted(base.keys(), key=lambda k: (stream_sort_key(k[0]), k[1]))
    by_stream = {}
    for stream, conf in pairs:
        entry = {"stream": stream, "config": conf,
                 "Ns": args.Ns, "Nt": args.Nt, "NfNc": Nf*Nc, "VNfNc": VNfNc}
        for name, m in composites.items():
            entry[name] = float(m.get((stream, conf), np.nan))
        by_stream.setdefault(stream, {})[conf] = entry

    payload = {"vars": {"by_stream": by_stream}}
    with open(args.outpickle, 'wb') as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Saved {sum(len(v) for v in by_stream.values())} (stream,config) entries → {args.outpickle}")

if __name__ == "__main__":
    main()
