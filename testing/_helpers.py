#
# _helpers.py
#
# Shared helpers for the AnalyzeDense test suite. They are used by the tests and
# by make_reference.py, so the reference values and the checks against them are
# produced the same way.
#

import os
import sys
import glob
import json
import subprocess

import numpy as np

TESTDIR = os.path.dirname(os.path.abspath(__file__))
CODEDIR = os.path.dirname(TESTDIR)
REFDIR = os.path.join(TESTDIR, "reference")

if CODEDIR not in sys.path:
    sys.path.insert(0, CODEDIR)

COMPOSITES_REF = os.path.join(REFDIR, "composites_synthetic.json")
PIPELINE_REF = os.path.join(REFDIR, "pipeline_str01.json")

# Settings for the end-to-end run on the example configurations in str0/ and str1/.
# They match run.bash.
PIPE = dict(
    streams=["str0", "str1"],
    pattern="dens1*.*", required_lines=26312,
    extra_pattern="dens2*.*", extra_required_lines=8008,
    Ns=40, Nt=8, NfNc=0.75, beta=6.26, nblocks=20,
)


# ---------------------------------------------------------------------------
# Synthetic input for compute_composites
# ---------------------------------------------------------------------------
def synthetic_R(seed: int = 12345, n_sh: int = 40, n_ind: int = 24) -> dict:
    """
    Deterministic fake per-config input with every term build_Dops needs.
    The D1 light and strange pools share a common component, so the cross-mass
    U-statistics differ noticeably from products of means.
    """
    rng = np.random.default_rng(seed)
    R = {}
    common_sh = rng.normal(size=n_sh)
    common_ind = rng.normal(size=n_ind)
    R["r1_ll_sh"] = 0.3 + common_sh + 0.5 * rng.normal(size=n_sh)
    R["r1_ss_sh"] = 0.1 + 0.8 * common_sh + 0.5 * rng.normal(size=n_sh)
    R["r1_ll_ind"] = 0.3 + common_ind + 0.5 * rng.normal(size=n_ind)
    R["r1_ss_ind"] = 0.1 + 0.8 * common_ind + 0.5 * rng.normal(size=n_ind)
    R["r1_ll"] = np.concatenate([R["r1_ll_sh"], R["r1_ll_ind"]])
    R["r1_ss"] = np.concatenate([R["r1_ss_sh"], R["r1_ss_ind"]])
    for base in ["r2", "r3", "r4", "r11", "r12", "r13", "r22", "r111", "r112", "r1111"]:
        for tag in ["ll", "ss"]:
            R[f"{base}_{tag}"] = rng.normal(loc=0.2, scale=1.0, size=n_sh)
    return R


def synthetic_composites() -> dict:
    """Run compute_composites on two synthetic configs → {name: {"s.cfg": value}}."""
    import make_table as mt
    base = {("a", 1): synthetic_R(seed=1), ("b", 7): synthetic_R(seed=2)}
    comps = mt.compute_composites(base, 8.0, 4.0, 0.75)
    return {name: {f"{k[0]}.{k[1]}": float(v) for k, v in sorted(m.items())}
            for name, m in sorted(comps.items())}


# ---------------------------------------------------------------------------
# End-to-end pipeline on str0/str1
# ---------------------------------------------------------------------------
# Run settings stored in the reference "jsonl" records; they are not results.
META_KEYS = ("Ns", "Nt", "NfNc", "VNfNc")


def run_pipeline(workdir: str) -> dict:
    """
    Run make_table.py → cumulants.py through their command lines, as analyze.bash
    does. Also computes the per-config D-composites in-process, since the table
    only holds A-observables. Returns
      {"jsonl": {"stream.config": {D: value}},   # per-config D-composites
       "table": {"keys": [...], "A": {A: [...]}},
       "fluc":  {observable: [T, mean, err, beta]}}
    """
    import make_table as mt
    import cumulants as cu
    p = PIPE
    table = os.path.join(workdir, "table.txt")
    flucdir = os.path.join(workdir, "flucdata")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

    def run(cmd):
        r = subprocess.run([sys.executable] + cmd, cwd=CODEDIR, env=env,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Command failed: {' '.join(cmd)}\n"
                               f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")
        return r

    r = run(["make_table.py", "--densecode", *p["streams"],
             "--pattern", p["pattern"], "--required-lines", str(p["required_lines"]),
             "--extra-pattern", p["extra_pattern"],
             "--extra-required-lines", str(p["extra_required_lines"]),
             "--Ns", str(p["Ns"]), "--Nt", str(p["Nt"]), "--NfNc", str(p["NfNc"]),
             "--workers", "4", "--out", table])
    # make_table.py only warns when a config fails; a test should fail instead.
    if "failed" in r.stdout:
        raise RuntimeError(f"Some configs failed in make_table.py:\n{r.stdout}")

    run(["cumulants.py", table, "--beta", str(p["beta"]),
         "--Ns", str(p["Ns"]), "--Nt", str(p["Nt"]),
         "--nblocks", str(p["nblocks"]), "--flucdir", flucdir])

    rows = mt.read_densecode([os.path.join(CODEDIR, s) for s in p["streams"]],
                             pattern=p["pattern"], extra_pattern=p["extra_pattern"],
                             required_lines=p["required_lines"],
                             extra_required_lines=p["extra_required_lines"],
                             Ns=p["Ns"], Nt=p["Nt"], NfNc=p["NfNc"], workers=4)
    keys, A = cu.read_table(table)
    return {"jsonl": {f"{s}.{c}": D for s, c, D in rows},
            "table": {"keys": keys, "A": {n: v.tolist() for n, v in A.items()}},
            "fluc": read_flucdir(flucdir)}


def reference_D(ref: dict) -> dict:
    """Per-config D-composites from a reference file, without the run settings."""
    return {k: {n: v for n, v in rec.items() if n not in META_KEYS}
            for k, rec in ref["jsonl"].items()}


def A_from_D(D_by_key: dict) -> tuple[list, dict]:
    """(keys, {A: array}) from per-config D-composites, in table row order."""
    import make_table as mt
    rows = [(k.rsplit(".", 1)[0], int(k.rsplit(".", 1)[1]), D) for k, D in D_by_key.items()]
    rows.sort(key=lambda r: (mt.stream_sort_key(r[0]), r[1]))
    return [(s, c) for s, c, _ in rows], mt.densecode_A(rows, mt.read_formula_txt(mt.A_FORMULAS))


def read_flucdir(flucdir: str) -> dict:
    """{observable: [T, mean, err, beta]} from the one-line flucdata files."""
    out = {}
    for path in sorted(glob.glob(os.path.join(flucdir, "*.txt"))):
        name = os.path.basename(path)[:-4]
        rows = np.atleast_2d(np.loadtxt(path))
        if rows.shape[0] != 1:
            raise ValueError(f"{path}: expected exactly one line, got {rows.shape[0]}")
        out[name] = [float(x) for x in rows[0]]
    return out


def load_json(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def assert_dicts_close(got, ref, *, rtol, atol=0.0, path="") -> None:
    """Compare nested dicts/lists of floats key by key, with readable failures."""
    if isinstance(ref, dict):
        assert isinstance(got, dict), f"{path}: expected dict"
        missing = sorted(set(ref) - set(got))
        extra = sorted(set(got) - set(ref))
        assert not missing and not extra, (
            f"{path}: key mismatch. missing={missing[:10]} extra={extra[:10]}")
        bad = []
        for k in ref:
            try:
                assert_dicts_close(got[k], ref[k], rtol=rtol, atol=atol, path=f"{path}/{k}")
            except AssertionError as e:
                bad.append(str(e))
        assert not bad, f"{len(bad)} mismatches, first few:\n" + "\n".join(bad[:15])
        return
    g = np.asarray(got, dtype=float)
    r = np.asarray(ref, dtype=float)
    assert g.shape == r.shape, f"{path}: shape {g.shape} != {r.shape}"
    ok = np.isclose(g, r, rtol=rtol, atol=atol, equal_nan=True)
    assert np.all(ok), f"{path}: got {g.tolist()} expected {r.tolist()}"
