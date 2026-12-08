#
# test_simulateqcd.py
#
# Reader for SIMULATeQCD Taylor-measurement output (make_table.read_simulateqcd_file and
# the [simulateqcd] source). One example configuration from str0/ is rewritten in
# SIMULATeQCD's format (one file per mass, SIMULATeQCD operator IDs, '# key = value'
# header) and must give exactly the D-composites of the original DenseCode files.
# Also checked: header mismatches, an unfinished file, a missing mass, the .collected
# files, and stream names from file or directory names.
#

import os
import shutil

import numpy as np
import pytest

import _helpers as H
import make_table as mt
import sources as so

CFG = 6300
MAIN = f"dens1l408f21b6260m002025m0810a_000.{CFG}"
EXTRA = f"dens2l408f21b6260m002025m0810a_000.{CFG}"
DC_TO_SQ = {dc: sq for sq, dc in mt.SIMULATEQCD_TO_DENSECODE.items()}
PAR = dict(Ns=40, Nt=8, NfNc=0.75, beta=6.26, workers=1)
SCHEMA = {t: keys for t, (_, keys) in mt.SOURCE_TYPES.items()}


def write_sq(df, path_for_mass, header):
    """Write a DenseCode table in SIMULATeQCD's format, one file per mass → list of paths."""
    df = df[df["opid"].isin(DC_TO_SQ)]
    ids = sorted({DC_TO_SQ[o] for o in df["opid"]}, key=str)        # SIMULATeQCD's tree order
    paths = []
    for m, g in df.groupby("quark_mass"):
        by_id = {DC_TO_SQ[o]: b.sort_values("randNo") for o, b in g.groupby("opid")}
        nvec = len(next(iter(by_id.values())))
        lines = [f"# {k} = {v}\n" for k, v in dict(header, num_random_vectors=nvec).items()]
        lines.append("#  Mass  Random Vector " + " ".join(f"Operator {i}" for i in ids) + "  #\n")
        for r in range(nvec):
            vals = " ".join(f"( {float(by_id[i]['Re'].iloc[r])!r} {float(by_id[i]['Im'].iloc[r])!r} )" for i in ids)
            lines.append(f"  {m:.6f}  {r}  {vals}  #\n")
        path = path_for_mass(m)
        with open(path, "w") as fh:
            fh.writelines(lines)
        paths.append(path)
    return paths


def header(cfg=CFG, lattice="40 40 40 8", beta="6.26"):
    return {"Lattice": lattice, "beta": beta, "conf_nr": cfg, "stream": "s1"}


@pytest.fixture
def sq_dir(tmp_path):
    """str0 config 6300 as SIMULATeQCD output in tmp_path/_s1 → (directory, main paths, extra paths)."""
    src = os.path.join(H.CODEDIR, "str0")
    if not os.path.isdir(src):
        pytest.skip("example data directory str0/ not found")
    d = tmp_path / "_s1"
    d.mkdir()
    out = {}
    for kind, name in (("taylor0", MAIN), ("taylor1", EXTRA)):
        df = mt.read_txt_to_df(os.path.join(src, name))
        out[kind] = write_sq(df, lambda m: str(d / f"{m:.6f}_{kind}_l408f21b6260_s1.{CFG}"), header())
        # the .collected summary files sit next to them and must be ignored
        for p in out[kind]:
            (d / (os.path.basename(p) + ".collected")).write_text("# ID ...\n")
    return d, out["taylor0"], out["taylor1"]


def expect(**kw):
    return dict(dict(PAR, config=CFG), **kw)


def composites(R):
    return mt.compute_composites({("x", CFG): R}, PAR["Ns"], PAR["Nt"], PAR["NfNc"])


def test_same_composites_as_densecode(sq_dir):
    d, main, extra = sq_dir
    R_dc = mt.read_config([os.path.join(H.CODEDIR, "str0", f) for f in (MAIN, EXTRA)],
                          H.PIPE["extra_pattern"])
    R_sq = mt.read_config(sorted(main + extra), "*_taylor1_*", "simulateqcd", expect())
    assert set(R_sq) == set(R_dc)
    for k in R_dc:
        np.testing.assert_array_equal(R_sq[k], R_dc[k], err_msg=k)
    c_dc, c_sq = composites(R_dc), composites(R_sq)
    for name in c_dc:
        assert c_sq[name] == c_dc[name], name


def test_source_section(sq_dir, tmp_path):
    d, _, _ = sq_dir
    path = tmp_path / "src.txt"
    for stream, label in (("file", "s1"), ("dir", "s1")):
        path.write_text(f"[simulateqcd]\ndirs = _s1\npattern = *_taylor0_*\n"
                        f"extra_pattern = *_taylor1_*\nstream = {stream}\n")
        keys, A = mt.read_all_sources(so.read_sources(str(path), SCHEMA), PAR)
        assert keys == [(label, CFG)]
        assert set(A) == set(mt.read_formula_txt(mt.A_FORMULAS))


@pytest.mark.parametrize("kw, msg", [
    (dict(Ns=32), r"Lattice = 40 40 40 8, but the parameter file has Ns=32 Nt=8"),
    (dict(beta=6.3), r"beta = 6.26, but the parameter file has beta=6.3"),
    (dict(config=6310), r"conf_nr = 6300, but the file name says 6310"),
])
def test_header_must_match(sq_dir, kw, msg):
    _, main, _ = sq_dir
    with pytest.raises(ValueError, match=msg):
        mt.read_simulateqcd_file(main[0], expect(**kw))


def test_unfinished_file(sq_dir):
    _, main, _ = sq_dir
    with open(main[1]) as fh:
        lines = fh.readlines()
    with open(main[1], "w") as fh:
        fh.writelines(lines[:-3])                       # killed 3 vectors before the end
    with pytest.raises(ValueError, match="noise vectors \\(still running\\?\\)"):
        mt.read_config(main, "*_taylor1_*", "simulateqcd", expect())


def test_missing_mass(sq_dir):
    _, main, extra = sq_dir
    with pytest.raises(ValueError, match="expected 2 quark masses"):
        mt.read_config([main[0]] + extra, "*_taylor1_*", "simulateqcd", expect())


def test_extra_run_optional(sq_dir):
    _, main, _ = sq_dir
    R = mt.read_config(main, "*_taylor1_*", "simulateqcd", expect())
    assert R["r1_ll_ind"].size == 0 and R["r1_ll"].size == R["r1_ll_sh"].size > 0


def test_stream_names():
    assert mt.parse_stream_config("0.001320_taylor0_l6416f21b7010m00132m0357_s12.1480") == ("s12", 1480)
    assert mt.parse_stream_config("densl6416f21b7054m00129m0348_10.1245") == ("10", 1245)
    assert mt.parse_stream_config("dens0l6416f21b7010m00132m0357.1100", "_s33") == ("s33", 1100)
    assert mt.parse_stream_config("densl6416f21b7010m00132m0357_33.100",
                                  letter="s") == ("s33", 100)
    assert mt.parse_stream_config("x.100", "run_l6416f21b7010m00132m0357_s33") == ("s33", 100)
    assert mt.parse_stream_config("x_s12.100", letter="t") == ("s12", 100)   # has a letter
    with pytest.raises(ValueError):
        mt.parse_stream_config("dens0l6416f21b7010m00132m0357.1100")
    with pytest.raises(ValueError):
        mt.parse_stream_config("0.001320_taylor0_x_s1.1480.collected", "_s1")
    assert sorted(["s10", "s2", "s1"], key=mt.stream_sort_key) == ["s1", "s2", "s10"]


@pytest.mark.parametrize("name, letter, canonical", [
    ("s33", None, "s33"), ("_s33", None, "s33"), ("run_l6416f21b7010m00132m0357_s33", None, "s33"),
    ("33", "s", "s33"), ("33", None, "33"), ("000", None, "000"), ("000", "a", "a000"),
    ("str0", None, "str0"), ("str0", "s", "str0"), ("a", None, "a"),
])
def test_canonical_stream(name, letter, canonical):
    assert mt.canonical_stream(name, letter) == canonical


def test_streams_split_between_codes(sq_dir, tmp_path, capsys):
    """_s1 holds SIMULATeQCD output and _s2 DenseCode output; both sections use _s*."""
    shutil.copytree(os.path.join(H.CODEDIR, "str0"), tmp_path / "_s2")
    path = tmp_path / "src.txt"
    path.write_text("""
[simulateqcd]
dirs = _s*
pattern = *_taylor0_*
extra_pattern = *_taylor1_*
stream = dir

[densecode]
dirs = _s*
pattern = dens1*.*
extra_pattern = dens2*.*
stream = dir
""")
    keys, _ = mt.read_all_sources(so.read_sources(str(path), SCHEMA), PAR)
    assert keys[0] == ("s1", CFG) and len(keys) == 11
    assert all(s == "s2" for s, _ in keys[1:])
    out = capsys.readouterr().out
    assert "WARNING" not in out
    assert "1 of 2 directories have no files matching *_taylor0_* or *_taylor1_*: _s2" in out
    assert "1 of 2 directories have no files matching dens1*.* or dens2*.*: _s1" in out
