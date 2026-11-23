#!/usr/bin/env python3
import os, re, glob, argparse, json, hashlib, fnmatch
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

# ---------- config ----------
VERSION = "DOBS_JSONL_v2_unbiased_pools_2026-03-04_softExtra"

# ---------- filename parse ----------
DENS_NAME = re.compile(r'.*?(?:_(?P<stream_num>\d+)|(?P<stream>[A-Za-z]))\.(?P<config>\d+)(?:\.d)?\Z')
def parse_stream_config(fname: str) -> Tuple[str, int]:
    b = os.path.basename(fname)
    m = DENS_NAME.match(b)
    if not m: raise ValueError(f"Unrecognized dens filename: {b}")
    stream = m.group('stream_num') or m.group('stream')
    return stream, int(m.group('config'))
def stream_sort_key(s: str): return (0, s) if not s.isdigit() else (1, int(s))

# ---------- strict CSV reader ----------
def read_txt_to_df(path: str, required_lines: Optional[int], csv_engine: str='c') -> pd.DataFrame:
    df = pd.read_csv(
        path, header=None, sep=r'\s+',
        usecols=[0,1,2,3,4],
        names=['opid','randNo','quark_mass','Re','Im'],
        dtype={'opid':'int16','randNo':'int32','quark_mass':'float64','Re':'float64','Im':'float64'},
        engine=csv_engine, memory_map=True, na_filter=False
    )
    if required_lines is not None and len(df) != required_lines:
        raise ValueError(f"line-count {len(df)} != {required_lines}")
    for col in ('quark_mass','Re','Im'):
        if not np.isfinite(df[col].to_numpy()).all():
            raise ValueError(f"NaN/Inf in {col}")
    if (df['opid'] <= 0).any(): raise ValueError("invalid opid")
    return df

# ---------- operator mapping ----------
BASE_TO_OPID = {'r1':2, 'r2':3,'r3':4,'r4':5,'r11':12,'r13':14, 'r21':13, 'r22':18, 'r111':62, 'r211':63, 'r1111':312}
OPS = [
    ('r1_ll','Im'),('r1_ss','Im'),('r2_ll','Re'),('r2_ss','Re'),('r3_ll','Im'),('r3_ss','Im'),('r13_ll','Re'),('r13_ss','Re'),
    ('r11_ll','Re'),('r11_ss','Re'),('r21_ll','Im'),('r21_ss','Im'),('r4_ll','Re'),('r4_ss','Re'),
    ('r22_ll','Re'),('r22_ss','Re'),('r111_ll','Im'),('r111_ss','Im'),
    ('r211_ll','Re'),('r211_ss','Re'),('r1111_ll','Re'),('r1111_ss','Re')
]
TERMS_TO_COPY = {'r21_ll':'r12_ll','r21_ss':'r12_ss','r211_ll':'r112_ll','r211_ss':'r112_ss'}
def base_of(term: str) -> str: return term.split('_')[0]
def mass_tag_of(term: str) -> str: return 'ml' if term.endswith('_ll') else ('ms' if term.endswith('_ss') else None)

def discover_masses_for_opid(conf_df: pd.DataFrame, opid: int, round_dp: int = 12):
    vals = conf_df.loc[conf_df['opid']==opid, 'quark_mass'].to_numpy()
    if vals.size == 0: raise ValueError(f"No rows for opid={opid}")
    uniq = np.unique(np.round(vals, round_dp))
    if uniq.size < 2: return float(uniq[0]), float(uniq[0])
    return float(np.min(uniq)), float(np.max(uniq))

def select_series(conf_df: pd.DataFrame, opid: int, mass_tag: str, col: str, mass_atol: float = 1e-12) -> np.ndarray:
    ml, ms = discover_masses_for_opid(conf_df, opid)
    target = ml if mass_tag == 'ml' else ms
    sub = conf_df[(conf_df['opid']==opid) & (np.isclose(conf_df['quark_mass'], target, rtol=0.0, atol=mass_atol))][['randNo', col]]
    if sub.empty: raise ValueError("Empty selection for requested opid/mass_tag")
    return sub.sort_values('randNo')[col].to_numpy()

# ---------- U-stat helpers ----------
def _mean_arr(a: np.ndarray) -> float: return float(np.mean(a)) if a.size else np.nan
def Obsmean(obj):
    if isinstance(obj, dict): return {k: _mean_arr(v) for k, v in obj.items()}
    return _mean_arr(np.asarray(obj))

def _u_stat_single_power(a: np.ndarray, k: int) -> float:
    n = a.size
    if k == 1: return _mean_arr(a)
    if n < k:  return np.nan
    s1 = float(np.sum(a))
    if k == 2:
        s2 = float(np.sum(a*a)); return (s1*s1 - s2) / (n*(n-1))
    if k == 3:
        s2 = float(np.sum(a*a)); s3 = float(np.sum(a*a*a))
        return (s1**3 - 3*s1*s2 + 2*s3) / (n*(n-1)*(n-2))
    if k == 4:
        s2 = float(np.sum(a*a)); s3 = float(np.sum(a*a*a)); s4 = float(np.sum(a*a*a*a))
        num = (s1**4 - 6*s1*s1*s2 + 3*s2*s2 + 8*s1*s3 - 6*s4)
        den = n*(n-1)*(n-2)*(n-3); return num/den
    raise ValueError("k must be 1..4")

def _u_stat_mix(arrs: List[np.ndarray]) -> float:
    """
    Unbiased mixed-product U-statistic for equal-length, aligned arrays.

    IMPORTANT: This is safe ONLY when all arrays come from the SAME noise pool
    and are aligned element-by-element (same source index in the same slot).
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
    def S2(i,j): return float(np.sum(A[i]*A[j]))
    def S3(i,j,k): return float(np.sum(A[i]*A[j]*A[k]))
    def S4(i,j,k,l): return float(np.sum(A[i]*A[j]*A[k]*A[l]))

    if k == 2:
        return (s[0]*s[1] - S2(0,1)) / (n*(n-1))

    if k == 3:
        num = (s[0]*s[1]*s[2]
               - (S2(0,1)*s[2] + S2(0,2)*s[1] + S2(1,2)*s[0])
               + 2*S3(0,1,2))
        return num/(n*(n-1)*(n-2))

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
        return num/(n*(n-1)*(n-2)*(n-3))

    raise ValueError("len(arrs) must be 1..4")

def ObsunbProduct(objs_tuple, power_or_one: int = 1):
    objs = list(objs_tuple)
    if all(isinstance(o, dict) for o in objs):
        keys = sorted(set(objs[0]).intersection(*objs[1:])) if len(objs)>1 else sorted(objs[0].keys())
        out = {}
        for k in keys:
            arrs = [np.asarray(o[k]) for o in objs]
            out[k] = (_u_stat_single_power(arrs[0], power_or_one) if len(arrs)==1 else _u_stat_mix(arrs))
        return out
    arrs = [np.asarray(o) for o in objs]
    return _u_stat_single_power(arrs[0], power_or_one) if len(arrs)==1 else _u_stat_mix(arrs)

# ---------- D-ops with per-key deterministic RNG ----------
def _seed_for_key(key: Tuple[str,int]) -> int:
    h = hashlib.blake2b(f"{key[0]}:{key[1]}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little", signed=False)

def build_Dops(results: dict):
    """
    Build D-operator noise arrays per (stream, config) key.

    We keep three D1 pools:
      - *_sh  : D1 measured in the same file/pool as D2/D3/D4 (shared pool, typically 500)
      - *_ind : D1 measured in extra D1-only files (independent pool, if present)
      - *_all : concatenation of shared + independent (use for pure D1^k terms)
    """
    # D1 pools
    D1u_all, D1d_all, D1s_all = {}, {}, {}
    D1u_ind, D1d_ind, D1s_ind = {}, {}, {}
    D1u_sh,  D1d_sh,  D1s_sh  = {}, {}, {}

    # D2/D3/D4
    D2u, D2d, D2s = {}, {}, {}
    D3u, D3d, D3s = {}, {}, {}
    D4u, D4d, D4s = {}, {}, {}

    required = [
        # D1 pools
        'r1_ll', 'r1_ss',           # all
        'r1_ll_ind', 'r1_ss_ind',   # independent (may be empty arrays)
        'r1_ll_sh', 'r1_ss_sh',     # shared (aligned with D2/D3/D4)

        # needed for D2/D3/D4
        'r2_ll','r2_ss','r3_ll','r3_ss','r4_ll','r4_ss',
        'r11_ll','r11_ss','r12_ll','r12_ss','r13_ll','r13_ss',
        'r22_ll','r22_ss',
        'r111_ll','r111_ss','r112_ll','r112_ss','r1111_ll','r1111_ss'
    ]

    for key, R in results.items():
        missing = [k for k in required if k not in R]
        if missing:
            raise KeyError(f"Missing terms for {key}: {missing}")

        # D1 pools
        D1u_all[key] = R['r1_ll'];      D1d_all[key] = D1u_all[key]
        D1s_all[key] = R['r1_ss']

        D1u_ind[key] = R['r1_ll_ind'];  D1d_ind[key] = D1u_ind[key]
        D1s_ind[key] = R['r1_ss_ind']

        D1u_sh[key]  = R['r1_ll_sh'];   D1d_sh[key]  = D1u_sh[key]
        D1s_sh[key]  = R['r1_ss_sh']

        # D2/D3/D4 (shared pool)
        D2u[key] = R['r2_ll'] - R['r11_ll']
        D2d[key] = D2u[key]
        D2s[key] = R['r2_ss'] - R['r11_ss']

        D3u[key] = R['r3_ll'] - 3*R['r12_ll'] + 2*R['r111_ll']
        D3d[key] = D3u[key]
        D3s[key] = R['r3_ss'] - 3*R['r12_ss'] + 2*R['r111_ss']

        D4u[key] = R['r4_ll'] - 4*R['r13_ll'] - 3*R['r22_ll'] + 12*R['r112_ll'] - 6*R['r1111_ll']
        D4d[key] = D4u[key]
        D4s[key] = R['r4_ss'] - 4*R['r13_ss'] - 3*R['r22_ss'] + 12*R['r112_ss'] - 6*R['r1111_ss']

    return {
        'D1uops_all': D1u_all, 'D1dops_all': D1d_all, 'D1sops_all': D1s_all,
        'D1uops_ind': D1u_ind, 'D1dops_ind': D1d_ind, 'D1sops_ind': D1s_ind,
        'D1uops_sh':  D1u_sh,  'D1dops_sh':  D1d_sh,  'D1sops_sh':  D1s_sh,
        'D2uops': D2u, 'D2dops': D2d, 'D2sops': D2s,
        'D3uops': D3u, 'D3dops': D3d, 'D3sops': D3s,
        'D4uops': D4u, 'D4dops': D4d, 'D4sops': D4s,
    }


#def build_Dops(results: dict):
#    D1u,D1d,D1s = {},{},{};
#    D2u,D2d,D2s = {},{},{};
#    D3u,D3d,D3s = {},{},{};
#    D4u,D4d,D4s = {},{},{};
#    required = ['r1_ll','r1_ss','r2_ll','r3_ll','r4_ll','r3_ss','r4_ss','r13_ll','r13_ss','r2_ss','r11_ll','r11_ss','r22_ll','r22_ss',
#                'r12_ll','r12_ss','r111_ll','r111_ss','r112_ll','r112_ss','r1111_ll','r1111_ss']
#    for key, R in results.items():
#        missing = [k for k in required if k not in R]
#        if missing: raise KeyError(f"Missing terms for {key}: {missing}")
#        n = R['r2_ll'].size
#        rng = np.random.default_rng(_seed_for_key(key))
#        def shuffle_slice(arr, n):
#            idx = rng.permutation(arr.size); take = min(n, arr.size)
#            out = arr[idx[:take]]
#            if n > arr.size: out = np.concatenate([out, arr[idx[:(n - arr.size)]]])
#            return out
#        D1u[key]=R['r1_ll']; D1d[key]=D1u[key]; D1s[key]=R['r1_ss']
#        D2u[key]=R['r2_ll']-R['r11_ll']; D2d[key]=D2u[key]; D2s[key]=R['r2_ss']-R['r11_ss']
#        D3u[key]=R['r3_ll']-3*R['r12_ll']+2*R['r111_ll']; D3d[key]=D3u[key]
#        D3s[key]=R['r3_ss']-3*R['r12_ss']+2*R['r111_ss']
#        D4u[key]=R['r4_ll']-4*R['r13_ll']-3*R['r22_ll']+12*R['r112_ll']-6*R['r1111_ll']; D4d[key]=D4u[key]
#        D4s[key]=R['r4_ss']-4*R['r13_ss']-3*R['r22_ss']+12*R['r112_ss']-6*R['r1111_ss']
#    return {'D1uops':D1u,'D1dops':D1d,'D1sops':D1s,'D2uops':D2u,'D2dops':D2d,'D2sops':D2s,
#            'D3uops':D3u,'D3dops':D3d,'D3sops':D3s,'D4uops':D4u,'D4dops':D4d,'D4sops':D4s}

def dmul(a,b):
    if isinstance(a,dict) and isinstance(b,dict): return {k: float(a[k])*float(b[k]) for k in set(a)&set(b)}
    if isinstance(a,dict): s=float(b); return {k: float(v)*s for k,v in a.items()}
    if isinstance(b,dict): s=float(a); return {k: s*float(v) for k,v in b.items()}
    return float(a)*float(b)
def Obsmean_dict(d): return {k: _mean_arr(v) for k,v in d.items()}

# ---------- composites ----------
from typing import Dict, Tuple

def compute_composites(base: dict, Ns: float, Nt: float, NfNc: float) -> Dict[str, Dict[Tuple[str,int], float]]:
    """
    Build composite scalar observables for every (stream, config) in `base`.

    Approximation used here (your "first approximation"):
      - All D1 operators (u/d/s) are treated as *noise-correlated* with each other.
        (i.e. products involving only D1 across masses must use joint U-statistics.)
      - D1 operators are treated as *noise-independent* from D2/D3/D4 operators.
        (i.e. any factor involving D2/D3/D4 can be factorized from D1 without stochastic bias.)

    This keeps the algebra simple while still addressing the dominant shared-noise issue:
    cross-mass (and cross-flavor) D1 products.
    """
    Dops = build_Dops(base)
    VNfNc = (Ns ** 3) * Nt * NfNc

    # D1: use the full pool (shared + extra), since we assume D1 ⟂ (D2,D3,D4)
    D1u = Dops['D1uops_all']
    D1d = Dops['D1dops_all']
    D1s = Dops['D1sops_all']

    # D2/D3/D4 (shared pool)
    D2u, D2d, D2s = Dops['D2uops'], Dops['D2dops'], Dops['D2sops']
    D3u, D3d, D3s = Dops['D3uops'], Dops['D3dops'], Dops['D3sops']
    D4u, D4d, D4s = Dops['D4uops'], Dops['D4dops'], Dops['D4sops']

    # helpers
    def mean(d):
        return Obsmean(d)

    def uprod(*ds, k=1):
        return ObsunbProduct(ds, k)

    def scal(x):
        return float(x)

    # means (per (stream,config))
    D1u_m = mean(D1u)
    D1d_m = D1u_m
    D1s_m = mean(D1s)

    D2u_m = mean(D2u)
    D2d_m = D2u_m
    D2s_m = mean(D2s)

    # -------------------------
    # 2nd order composites
    # -------------------------
    # Pure D1 powers: use U-stats
    D1s2   = dmul(-scal(VNfNc), uprod(D1s, k=2))
    D11ud  = dmul(-scal(VNfNc), uprod(D1u, k=2))
    D1u2   = D11ud
    D1d2   = D11ud

    # Cross-mass D1 product: D1u and D1s are correlated => joint U-stat
    D11us  = dmul(-scal(VNfNc), uprod(D1u, D1s))
    D11ds  = D11us

    # -------------------------
    # 4th order composites
    # -------------------------

    # Pure strange sector
    D1s4    = dmul((scal(VNfNc))**3, uprod(D1s, k=4))
    # D1 ⟂ D2,D3,D4  (approx): factorize D2/D3 from D1
    D1s2D2s = dmul(-(scal(VNfNc))**2, dmul(D2s_m, uprod(D1s, k=2)))
    D1sD3s  = dmul(-scal(VNfNc),      dmul(D1s_m, mean(D3s)))
    D2s2    = dmul(scal(VNfNc),       uprod(D2s, k=2))
    D4s_m   = mean(D4s)

    # Mixed d/u with s (d == u)
    # D1u correlated with D1s => joint U-stat for the D1-only part
    D1dD1s3   = dmul((scal(VNfNc))**3, uprod(D1u, D1s, D1s, D1s))
    D1dD1sD2s = dmul(-(scal(VNfNc))**2, dmul(D2s_m, uprod(D1u, D1s)))
    # D1 ⟂ D3 (approx): factorize
    D1dD3s    = dmul(-scal(VNfNc),      dmul(D1d_m, mean(D3s)))

    D1s3D1u   = D1dD1s3
    D1sD1uD2s = D1dD1sD2s
    D1uD3s    = D1dD3s

    # Quadratic × quadratic mixes
    # D1u correlated with D1s => joint U-stat for D1-only quartic product
    D1d2D1s2 = dmul((scal(VNfNc))**3, uprod(D1u, D1u, D1s, D1s))
    # D1 ⟂ D2 (approx): factorize D2
    D1d2D2s  = dmul(-(scal(VNfNc))**2, dmul(D2s_m, uprod(D1u, k=2)))
    D1s2D2d  = dmul(-(scal(VNfNc))**2, dmul(D2u_m, uprod(D1s, k=2)))
    # leave D2 cross-mass as in your existing pipeline (often independent by construction)
    D2dD2s   = dmul(scal(VNfNc), dmul(mean(D2d), mean(D2s)))

    D1s2D1u2 = D1d2D1s2
    D1s2D2u  = D1s2D2d
    D1u2D2s  = D1d2D2s
    D2sD2u   = D2dD2s

    # Cubic × linear mixes
    # D1u correlated with D1s => joint U-stat for D1-only quartic
    D1d3D1s   = dmul((scal(VNfNc))**3, uprod(D1u, D1u, D1u, D1s))
    # D1 ⟂ D2 (approx): factorize D2d mean times D1 cross product
    D1dD1sD2d = dmul(-(scal(VNfNc))**2, dmul(D2d_m, uprod(D1d, D1s)))
    # D1 ⟂ D3 (approx): factorize
    D1sD3d    = dmul(-scal(VNfNc),     dmul(D1s_m, mean(D3d)))

    D1sD1u3   = D1d3D1s
    D1sD1uD2u = D1dD1sD2d
    D1sD3u    = D1sD3d

    # Pure light sector (d/u)
    D1d4     = dmul((scal(VNfNc))**3, uprod(D1u, k=4))
    D1d2D2d  = dmul(-(scal(VNfNc))**2, dmul(D2u_m, uprod(D1u, k=2)))
    D1dD3d   = dmul(-scal(VNfNc),      dmul(D1d_m, mean(D3d)))
    D2d2     = dmul(scal(VNfNc),       uprod(D2u, k=2))
    D4d_m    = mean(D4u)

    # aliases for u
    D1u4     = D1d4
    D1u2D2u  = D1d2D2d
    D1uD3u   = D1dD3d
    D2u2     = D2d2
    D4u_m    = D4d_m

    # Mixed quadruples with d/u symmetry
    # D1-only parts: use joint U-stats; D2 factorizes (approx)
    D1dD1s2D1u = dmul((scal(VNfNc))**3, uprod(D1u, D1u, D1s, D1s))
    D1dD1uD2s  = dmul(-(scal(VNfNc))**2, dmul(D2s_m, uprod(D1u, k=2)))
    D1d2D1sD1u = dmul((scal(VNfNc))**3, uprod(D1u, D1u, D1u, D1s))
    D1sD1uD2d  = dmul(-(scal(VNfNc))**2, dmul(D2d_m, uprod(D1s, D1u)))

    D1dD1sD1u2 = D1d2D1sD1u
    D1dD1sD2u  = D1sD1uD2d
    D1sD1uD2s  = D1dD1sD2s

    # More aliases by symmetry
    D1d3D1u   = D1d4
    D1dD1u3   = D1d4
    D1dD1uD2d = D1d2D2d
    D1dD1uD2u = D1d2D2d
    D1uD3d    = D1dD3d
    D1dD3u    = D1uD3d

    D1d2D1u2  = D1d4
    D1d2D2u   = D1u2D2u
    D1u2D2d   = D1d2D2u
    D2dD2u    = D2d2

    composites = {
        # strange-only / 2nd & 4th
        'D1s2': D1s2, 'D2s': D2s_m, 'D1sD3s': D1sD3s, 'D1s4': D1s4,
        'D1s2D2s': D1s2D2s, 'D2s2': D2s2, 'D4s': D4s_m,

        # 2nd order light/strange mixes and light-only
        'D11ds': D11ds, 'D1dD1s3': D1dD1s3, 'D1dD1sD2s': D1dD1sD2s, 'D1dD3s': D1dD3s,
        'D11us': D11us, 'D11ud': D11ud, 'D1u2': D1u2, 'D2u': D2u_m, 'D1d2': D1d2, 'D2d': D2d_m,

        # quadratic × quadratic mixes
        'D1d2D1s2': D1d2D1s2, 'D1d2D2s': D1d2D2s, 'D1s2D2d': D1s2D2d, 'D2dD2s': D2dD2s,

        # cubic × linear
        'D1d3D1s': D1d3D1s, 'D1uD3s': D1uD3s, 'D1s2D2u': D1s2D2u, 'D1s2D1u2': D1s2D1u2, 'D1s3D1u': D1s3D1u,
        'D1dD1sD2d': D1dD1sD2d, 'D1sD3d': D1sD3d, 'D1u2D2s': D1u2D2s, 'D2sD2u': D2sD2u,

        # pure light (d) and aliases for u
        'D1d4': D1d4, 'D1d2D2d': D1d2D2d, 'D1dD3d': D1dD3d, 'D2d2': D2d2, 'D4d': D4d_m, 'D1dD3u': D1dD3u,
        'D1u4': D1u4, 'D1u2D2u': D1u2D2u, 'D1uD3u': D1uD3u, 'D2u2': D2u2, 'D4u': D4u_m,

        # mixed quadruples
        'D1dD1s2D1u': D1dD1s2D1u, 'D1dD1uD2s': D1dD1uD2s, 'D1d2D1sD1u': D1d2D1sD1u,
        'D1sD1uD2d': D1sD1uD2d, 'D1sD1uD2s': D1sD1uD2s, 'D1dD1sD1u2': D1dD1sD1u2, 'D1dD1sD2u': D1dD1sD2u,

        # aliases/symmetry-equivalent terms explicitly exported by your pipeline
        'D1d3D1u': D1d3D1u, 'D1dD1u3': D1dD1u3, 'D1dD1uD2d': D1dD1uD2d, 'D1dD1uD2u': D1dD1uD2u,
        'D1uD3d': D1uD3d, 'D1d2D1u2': D1d2D1u2, 'D1d2D2u': D1d2D2u, 'D1u2D2d': D1u2D2d,
        'D2dD2u': D2dD2u, 'D1sD1u3': D1sD1u3, 'D1sD1uD2u': D1sD1uD2u, 'D1sD3u': D1sD3u,
    }

    return composites

# ---------- discovery ----------
#def discover_pairs(stream_dir: str, pattern: str, extra_pattern: str):
#    mains = {}
#    for p in glob.glob(os.path.join(stream_dir, pattern)):
#        try:
#            s,c = parse_stream_config(p); mains[c] = {'main': p, 'extra': None}
#        except Exception: pass
#    for p in glob.glob(os.path.join(stream_dir, extra_pattern)):
#        try:
#            s,c = parse_stream_config(p)
#            if c in mains: mains[c]['extra'] = p
#        except Exception: pass
#    return dict(sorted(mains.items(), key=lambda kv: kv[0]))

def discover_pairs(stream_dir: str, pattern: str, extra_pattern: str):
    """
    Return {config: {'main': dens_path, 'extra': d1_dens_path}} ONLY when both exist.
    """
    mains, extras = {}, {}

    # collect dens*
    for p in glob.glob(os.path.join(stream_dir, pattern)):
        try:
            _, c = parse_stream_config(p)
            mains.setdefault(c, p)  # keep first seen
        except Exception:
            pass

    # collect d1_dens*
    for p in glob.glob(os.path.join(stream_dir, extra_pattern)):
        try:
            _, c = parse_stream_config(p)
            extras.setdefault(c, p)  # keep first seen
        except Exception:
            pass

    # only configs present in both
    common_cfgs = sorted(set(mains) & set(extras))
    missing_main  = sorted(set(extras) - set(mains))
    missing_extra = sorted(set(mains)  - set(extras))
    if missing_main:
        print(f"[INFO] {os.path.basename(stream_dir)}: {len(missing_main)} configs have d1_dens but no dens → {missing_main[:5]}{' ...' if len(missing_main)>5 else ''}")
    if missing_extra:
        print(f"[INFO] {os.path.basename(stream_dir)}: {len(missing_extra)} configs have dens but no d1_dens → {missing_extra[:5]}{' ...' if len(missing_extra)>5 else ''}")

    return {c: {'main': mains[c], 'extra': extras[c]} for c in common_cfgs}


def discover_files(stream_dir: str, patterns: List[str]) -> Dict[int, List[str]]:
    """
    Return {config: [paths...]} for all files matching any of the given glob patterns.

    This intentionally does NOT hard-code "main vs extra" file types.
    Downstream, we classify pools by content:
      - DN pool: any file containing at least one row with opid != 2
      - D1-only pool: files with only opid == 2
    """
    out: Dict[int, List[str]] = {}
    for pat in patterns:
        for p in glob.glob(os.path.join(stream_dir, pat)):
            try:
                _, c = parse_stream_config(p)
            except Exception:
                continue
            out.setdefault(c, []).append(p)
    for c in out:
        out[c] = sorted(set(out[c]))
    return dict(sorted(out.items(), key=lambda kv: kv[0]))



# ---------- JSONL helpers ----------
def jsonl_path(root: str, stream: str) -> str:
    d = os.path.join(root, f"stream={stream}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "composites.jsonl")

def load_existing_configs(jsonl_file: str) -> set[int]:
    keep: set[int] = set()
    if not os.path.exists(jsonl_file):
        return keep
    with open(jsonl_file, "r") as fh:
        for line2 in fh:
            if not line2.strip():
                continue
            try:
                rec = json.loads(line2)
                keep.add(int(rec.get("config")))
            except Exception:
                continue
    return keep

def append_jsonl(jsonl_file: str, record: Dict):
    with open(jsonl_file, "a") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")

def process_stream(stream_dir: str, args) -> Tuple[str, int]:
    patterns = list(args.patterns) if getattr(args, "patterns", None) else [args.pattern, args.extra_pattern]
    files_by_cfg = discover_files(stream_dir, patterns)
    if not files_by_cfg:
        return (os.path.basename(stream_dir), 0)

    # get stream label from the first file found
    first_cfg = next(iter(files_by_cfg))
    first_path = files_by_cfg[first_cfg][0]
    s0, _ = parse_stream_config(first_path)

    out_file = jsonl_path(args.export_jsonl, s0)
    existing = load_existing_configs(out_file) if not args.recompute else set()

    wrote = 0

    def _dedup_nonr1(df_in: pd.DataFrame) -> pd.DataFrame:
        r1mask = (df_in['opid'] == 2)
        keep_r1 = df_in.loc[r1mask]
        others = (df_in.loc[~r1mask]
                  .sort_values(["opid","quark_mass","randNo","Re","Im"])
                  .drop_duplicates(subset=["opid","quark_mass","randNo","Re","Im"], keep="first"))
        return pd.concat([keep_r1, others], ignore_index=True)

    def compute_one(cfg: int, paths: List[str]) -> int:
        # Read all candidate files for this config

        # Read + classify files for this config.
        #
        # Two modes:
        #  - Legacy mode (no --patterns): classify by filename using --extra-pattern (recommended with your current naming).
        #  - Generic mode (--patterns set): classify by content (opid!=2 => DN pool, opid==2 only => D1-only pool).
        dn_dfs: List[pd.DataFrame] = []
        extra_dfs: List[pd.DataFrame] = []

        legacy_name_mode = (getattr(args, 'patterns', None) is None) or (args.patterns is None)

        for pth in paths:
            df = read_txt_to_df(pth, required_lines=None, csv_engine=args.csv_engine)

            if legacy_name_mode:
                is_extra = fnmatch.fnmatch(os.path.basename(pth), args.extra_pattern)
                is_dn_pool = not is_extra
                # Optional warning: extra file unexpectedly contains opid!=2
                if is_extra and bool((df['opid'] != 2).any()):
                    # We will still treat it as extra, but later we will only use opid==2 from it.
                    pass
            else:
                # Generic/content mode
                is_dn_pool = bool((df['opid'] != 2).any())
                is_extra = (not is_dn_pool) and bool((df['opid'] == 2).all())
            # Line-count validation
            #
            # DN-pool files (the main dens*) are typically stable and we keep this strict by default.
            # Extra/D1-only files can legitimately contain additional opids (e.g. opid=1) or have
            # minor format differences, so we only warn on mismatches unless --strict-extra-lines is set.
            if is_dn_pool and (args.required_lines is not None) and (len(df) != args.required_lines):
                raise ValueError(f"{os.path.basename(pth)}: line-count {len(df)} != required_lines {args.required_lines}")
            if is_extra and (args.extra_required_lines is not None) and (len(df) != args.extra_required_lines):
                msg = f"{os.path.basename(pth)}: line-count {len(df)} != extra_required_lines {args.extra_required_lines}"
                if getattr(args, 'strict_extra_lines', False):
                    raise ValueError(msg)
                else:
                    print(f"[WARN] {s0} cfg {cfg}: {msg} (continuing; using only opid==2 from extra file)")
            df = _dedup_nonr1(df)
            if is_dn_pool:
                dn_dfs.append(df)
            if is_extra:
                extra_dfs.append(df)

        if not dn_dfs:
            raise ValueError(f"cfg={cfg}: no DN-pool file found")

        df_dn = pd.concat(dn_dfs, ignore_index=True)
        df_d1extra = pd.concat(extra_dfs, ignore_index=True) if extra_dfs else None
        if df_d1extra is not None:
            # keep only opid==2 from extra pool
            df_d1extra = df_d1extra[df_d1extra['opid'] == 2].copy()



        # Build base arrays R for THIS (stream,config)
        R: Dict[str, np.ndarray] = {}

        # --- non-D1 terms come from DN pool only (aligned shared pool) ---
        for term, col in OPS:
            if base_of(term) == 'r1':
                continue
            base = base_of(term)
            tag = mass_tag_of(term)
            R[term] = select_series(df_dn, BASE_TO_OPID[base], tag, col)

        # aliases
        for old_term, new_term in TERMS_TO_COPY.items():
            R[new_term] = R[old_term]

        # --- D1 shared pool from DN pool (aligned with D2/D3/D4) ---
        r1_ll_sh = select_series(df_dn, BASE_TO_OPID['r1'], 'ml', 'Im')
        r1_ss_sh = select_series(df_dn, BASE_TO_OPID['r1'], 'ms', 'Im')
        R['r1_ll_sh'] = np.asarray(r1_ll_sh)
        R['r1_ss_sh'] = np.asarray(r1_ss_sh)

        # --- D1 independent pool from D1-only files (may be empty) ---
        if df_d1extra is not None and len(df_d1extra):
            r1_ll_ind = select_series(df_d1extra, BASE_TO_OPID['r1'], 'ml', 'Im')
            r1_ss_ind = select_series(df_d1extra, BASE_TO_OPID['r1'], 'ms', 'Im')
            R['r1_ll_ind'] = np.asarray(r1_ll_ind)
            R['r1_ss_ind'] = np.asarray(r1_ss_ind)
        else:
            R['r1_ll_ind'] = np.array([], dtype=np.float64)
            R['r1_ss_ind'] = np.array([], dtype=np.float64)

        # --- D1 all pool (shared + independent) ---
        R['r1_ll'] = np.concatenate([R['r1_ll_sh'], R['r1_ll_ind']])
        R['r1_ss'] = np.concatenate([R['r1_ss_sh'], R['r1_ss_ind']])

        # Debug summary (useful sanity check)
        if args.io_workers <= 1:  # avoid spam in highly threaded mode
            print(f"[DBG] {s0}.{cfg}: files={len(paths)} "
                  f"D1ll_sh={R['r1_ll_sh'].size} D1ll_ind={R['r1_ll_ind'].size} D1ll_all={R['r1_ll'].size} "
                  f"D2ll={R['r2_ll'].size}")

        base_one = {(s0, int(cfg)): R}
        comps = compute_composites(base_one, args.Ns, args.Nt, args.NfNc)

        rec = {"version": VERSION, "stream": s0, "config": int(cfg),
               "Ns": args.Ns, "Nt": args.Nt, "NfNc": args.NfNc, "VNfNc": args.Ns**3 * args.Nt * args.NfNc}
        for name, mapping in comps.items():
            rec[name] = float(mapping[(s0, int(cfg))])

        append_jsonl(out_file, rec)
        return 1

    # submit only missing configs
    with ThreadPoolExecutor(max_workers=args.io_workers) as ex:
        futs = {}
        for cfg, paths in files_by_cfg.items():
            if (not args.recompute) and (cfg in existing):
                continue
            futs[ex.submit(compute_one, cfg, paths)] = cfg

        for f in as_completed(futs):
            try:
                wrote += f.result()
            except Exception as e:
                print(f"[WARN] Stream {s0} cfg {futs[f]} failed: {e}")

    print(f"[OK] stream {s0}: wrote {wrote} new configs → {out_file}")
    return (s0, wrote)
# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Compute per-config D-observables and append JSONL per stream.")
    ap.add_argument("stream_dirs", nargs="+", help="Stream dirs (e.g., /path/_s*)")
    ap.add_argument("--pattern", default="densl*.*")
    ap.add_argument("--required-lines", type=int, default=12000)
    ap.add_argument("--extra-pattern", default="d1_densl*.*")
    ap.add_argument("--extra-required-lines", type=int, default=6000)
    ap.add_argument("--strict-extra-lines", action="store_true",
                    help="If set, enforce exact --extra-required-lines for extra (d1_dens*) files; otherwise only warn on mismatches.")
    ap.add_argument("--patterns", nargs="+", default=None,
                    help="Optional list of glob patterns to discover files per config. If set, overrides --pattern/--extra-pattern.")
    ap.add_argument("--Ns", type=float, default=64.0)
    ap.add_argument("--Nt", type=float, default=16.0)
    ap.add_argument("--NfNc", type=float, default=0.75)
    ap.add_argument("--export-jsonl", required=True, help="Root directory to write stream=*/composites.jsonl")
    ap.add_argument("--streams-workers", type=int, default=1, help="processes across streams")
    ap.add_argument("--io-workers", type=int, default=8, help="threads per stream for CSV parsing")
    ap.add_argument("--csv-engine", choices=["c"], default="c")
    ap.add_argument("--recompute", action="store_true", help="recompute even if config already exists in JSONL")
    args = ap.parse_args()

    stream_dirs = sorted(set(args.stream_dirs))
    print(f"[INFO] Streams to process: {len(stream_dirs)}; export root: {args.export_jsonl}")

    total_new = 0
    if args.streams_workers > 1:
        with ProcessPoolExecutor(max_workers=args.streams_workers) as pp:
            futs = {pp.submit(process_stream, d, args): d for d in stream_dirs}
            for f in as_completed(futs):
                _, wrote = f.result(); total_new += wrote
    else:
        for d in stream_dirs:
            _, wrote = process_stream(d, args); total_new += wrote

    print(f"[DONE] wrote {total_new} new configs total.")

if __name__ == "__main__":
    main()
