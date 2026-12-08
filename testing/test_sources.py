#
# test_sources.py
#
# Sources file reader (sources.read_sources) and how make_table.py combines the
# sources it lists: several sections of one type with different file patterns,
# binary + DenseCode together, and the same configuration listed twice.
#

import os
import shutil

import numpy as np
import pytest

import _helpers as H
import make_table as mt
import sources as so
from test_binary import write_binary

SCHEMA = {t: keys for t, (_, keys) in mt.SOURCE_TYPES.items()}
PAR = dict(Ns=40, Nt=8, NfNc=0.75, beta=6.26, workers=2)


def write(path, text):
    path.write_text(text)
    return str(path)


# --- parser ------------------------------------------------------------------
def test_parse_several_sections(tmp_path):
    for d in ("sa", "sb", "other"):
        (tmp_path / d).mkdir()
    (tmp_path / "old.bin").write_bytes(b"")
    path = write(tmp_path / "src.txt", """# comment
[binary]
path = old.bin          # relative to the sources file

[densecode first]
dirs = s*
pattern = densl*.*
extra_pattern = d1_densl*.*

[densecode]
dirs = other
       sa                # continuation line; sa is not repeated
pattern = dens1*.*
extra_pattern = dens2*.*
""")
    srcs = so.read_sources(path, SCHEMA)
    assert [s.type for s in srcs] == ["binary", "densecode", "densecode"]
    assert srcs[1].label == "densecode first"
    assert srcs[0].opts == {"path": str(tmp_path / "old.bin"), "factor": 4/3, "stream": "oldbin"}
    assert srcs[1].opts["dirs"] == [str(tmp_path / "sa"), str(tmp_path / "sb")]
    assert srcs[2].opts == {"dirs": [str(tmp_path / "other"), str(tmp_path / "sa")],
                            "pattern": "dens1*.*", "extra_pattern": "dens2*.*", "stream": "file",
                            "stream_letter": None}


@pytest.mark.parametrize("text, msg", [
    ("", "no sources"),
    ("[unknowncode]\n", "expected \\[type\\]"),
    ("[densecode]\ndirs = d\npattern = a\nextra_pattern = b\nstream = name\n", "expected one of file, dir"),
    ("dirs = x\n", "before the first"),
    ("[densecode]\ndirs = d\npattern = a\n", "missing extra_pattern"),
    ("[densecode]\ndirs = d\npattern = a\nextra_pattern = b\nfoo = 1\n", "unknown key 'foo'"),
    ("[densecode]\ndirs = d\npattern = a\npattern = b\nextra_pattern = b\n", "more than once"),
    ("[densecode]\ndirs = nope*\npattern = a\nextra_pattern = b\n", "matches no directory"),
    ("[binary]\npath = missing.bin\n", "no such file"),
    ("[binary]\npath = old.bin\nfactor = four\n", "factor"),
    ("[densecode\n", "bad section header"),
    ("[densecode]\njunk\n", "expected"),
    ("[densecode]\ndirs = d\npattern = a\nextra_pattern = b\nstream_letter = st\n", "single letter"),
])
def test_parse_errors(tmp_path, text, msg):
    (tmp_path / "d").mkdir()
    (tmp_path / "old.bin").write_bytes(b"")
    with pytest.raises(ValueError, match=msg):
        so.read_sources(write(tmp_path / "src.txt", text), SCHEMA)


# --- combining sources -------------------------------------------------------
@pytest.fixture
def renamed_str1(tmp_path):
    """A copy of str1/ whose files follow another naming scheme (main: m*, D1-only: x*)."""
    src = os.path.join(H.CODEDIR, "str1")
    if not os.path.isdir(src):
        pytest.skip("example data directory str1/ not found")
    dst = tmp_path / "elsewhere"
    dst.mkdir()
    for f in os.listdir(src):
        new = ("m" if f.startswith("dens1") else "x") + f
        shutil.copy(os.path.join(src, f), dst / new)
    return dst


def test_sections_with_different_patterns(tmp_path, renamed_str1):
    path = write(tmp_path / "src.txt", f"""
[densecode]
dirs = {H.CODEDIR}/str0
pattern = dens1*.*
extra_pattern = dens2*.*

[densecode]
dirs = {renamed_str1}
pattern = mdens1*.*
extra_pattern = xdens2*.*
""")
    keys, A = mt.read_all_sources(so.read_sources(path, SCHEMA), PAR)

    one = write(tmp_path / "one.txt", f"""
[densecode]
dirs = {H.CODEDIR}/str0 {H.CODEDIR}/str1
pattern = dens1*.*
extra_pattern = dens2*.*
""")
    keys_ref, A_ref = mt.read_all_sources(so.read_sources(one, SCHEMA), PAR)
    assert keys == keys_ref
    for n in A_ref:
        np.testing.assert_array_equal(A[n], A_ref[n])


def test_same_config_in_two_sections_keeps_the_first(tmp_path, renamed_str1, capsys):
    """[b] repeats str1's configs under other file names: they are taken from [a] only."""
    path = write(tmp_path / "src.txt", f"""
[densecode a]
dirs = {H.CODEDIR}/str0 {H.CODEDIR}/str1
pattern = dens1*.*
extra_pattern = dens2*.*

[densecode b]
dirs = {renamed_str1}
pattern = mdens1*.*
extra_pattern = xdens2*.*
""")
    keys, A = mt.read_all_sources(so.read_sources(path, SCHEMA), PAR)
    out = capsys.readouterr().out
    assert "configs also come from [densecode a]" in out
    assert "no configurations that earlier sources do not already have" in out

    one = write(tmp_path / "one.txt", f"""
[densecode]
dirs = {H.CODEDIR}/str0 {H.CODEDIR}/str1
pattern = dens1*.*
extra_pattern = dens2*.*
""")
    keys_ref, A_ref = mt.read_all_sources(so.read_sources(one, SCHEMA), PAR)
    assert keys == keys_ref
    for n in A_ref:
        np.testing.assert_array_equal(A[n], A_ref[n])


def test_partial_overlap_keeps_the_first(tmp_path, renamed_str1, capsys):
    """[a] has str1 only; [b] has str0 (new) and a copy of str1 (already in [a])."""
    path = write(tmp_path / "src.txt", f"""
[densecode a]
dirs = {renamed_str1}
pattern = mdens1*.*
extra_pattern = xdens2*.*

[densecode b]
dirs = {H.CODEDIR}/str0 {H.CODEDIR}/str1
pattern = dens1*.*
extra_pattern = dens2*.*
""")
    keys, A = mt.read_all_sources(so.read_sources(path, SCHEMA), PAR)
    out = capsys.readouterr().out
    n1 = len(os.listdir(renamed_str1)) // 2          # one main and one D1-only file per config
    assert f"{n1} configs also come from [densecode a]" in out
    assert [s for s, _ in keys] == ["001"] * n1 + ["000"] * (len(keys) - n1)
    assert len(set(keys)) == len(keys)


def test_same_config_in_two_directories_keeps_the_first(tmp_path, capsys):
    """One section whose two directories hold the same stream: the first is kept."""
    src = os.path.join(H.CODEDIR, "str0")
    if not os.path.isdir(src):
        pytest.skip("example data directory str0/ not found")
    shutil.copytree(src, tmp_path / "a")
    shutil.copytree(src, tmp_path / "b")
    path = write(tmp_path / "src.txt", "[densecode]\ndirs = a b\npattern = dens1*.*\n"
                                       "extra_pattern = dens2*.*\n")
    keys, _ = mt.read_all_sources(so.read_sources(path, SCHEMA), PAR)
    out = capsys.readouterr().out
    assert len(keys) == len(set(keys)) == len(os.listdir(src)) // 2
    assert "configs are in more than one directory; keeping the first" in out


def test_one_directory_per_config_with_stream_letter(tmp_path, capsys):
    """
    Yu's layout: run_..._s05/run_..._05.<cfg>/ holds one config, and the file names drop
    the stream's letter (..._05.<cfg>). With stream_letter = s these are stream s05, the
    same stream as a directory _s05 elsewhere, so the overlap is recognized.
    """
    src = os.path.join(H.CODEDIR, "str0")
    if not os.path.isdir(src):
        pytest.skip("example data directory str0/ not found")
    files = sorted(os.listdir(src))
    for f in files:                                  # e.g. dens1l408..._000.6300
        cfg = f.rsplit(".", 1)[1]
        d = tmp_path / "yu" / "run_x_s05" / f"run_x_05.{cfg}"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(os.path.join(src, f), d / f.replace("_000.", "_05."))
    shutil.copytree(src, tmp_path / "_s05")          # stream_from = dir: s05 as well
    path = write(tmp_path / "src.txt", """
[densecode mine]
dirs = _s05
pattern = dens1*.*
extra_pattern = dens2*.*
stream = dir

[densecode yu]
dirs = yu/run_*_s*/run_*.*
pattern = dens1*
extra_pattern = dens2*
stream_letter = s
""")
    keys, _ = mt.read_all_sources(so.read_sources(path, SCHEMA), PAR)
    out = capsys.readouterr().out
    n = len(files) // 2
    assert len(keys) == n and all(s == "s05" for s, _ in keys)
    assert f"{n} configs also come from [densecode mine]" in out

    # alone, Yu's section gives the same keys
    write(tmp_path / "yu.txt", "\n".join(open(path).read().split("\n")[7:]))
    keys_yu, _ = mt.read_all_sources(so.read_sources(str(tmp_path / "yu.txt"), SCHEMA), PAR)
    assert keys_yu == keys


def test_binary_and_densecode(tmp_path):
    if not os.path.isdir(os.path.join(H.CODEDIR, "str0")):
        pytest.skip("example data directory str0/ not found")
    rows = np.random.default_rng(5).normal(size=(3, mt.BINARY_NCOLS))
    rows[:, 0] = 1.0
    write_binary(tmp_path / "a.bin", rows)
    write_binary(tmp_path / "b.bin", rows[:2])
    path = write(tmp_path / "src.txt", f"""
[binary]
path = a.bin
[binary]
path = b.bin
stream = oldbin2
factor = 1
[densecode]
dirs = {H.CODEDIR}/str0
pattern = dens1*.*
extra_pattern = dens2*.*
""")
    keys, A = mt.read_all_sources(so.read_sources(path, SCHEMA), PAR)
    assert keys[:5] == [("oldbin", 0), ("oldbin", 1), ("oldbin", 2), ("oldbin2", 0), ("oldbin2", 1)]
    assert len(keys) == 5 + 10 and all(s == "000" for s, _ in keys[5:])
    # the example DenseCode files have r11111 and r111111, so the linear-mu AL... are kept too
    assert list(A) == list(mt.BINARY_COLUMNS) + list(mt.BINARY_LINEAR_COLUMNS)
    for name in ("A002", "AL006"):
        col = {**mt.BINARY_COLUMNS, **mt.BINARY_LINEAR_COLUMNS}[name]
        np.testing.assert_array_equal(A[name][:5], np.r_[4/3 * rows[:, col], rows[:2, col]])

    # two binaries with the default stream name collide
    write(tmp_path / "src.txt", "[binary]\npath = a.bin\n[binary]\npath = b.bin\n")
    with pytest.raises(ValueError, match="oldbin config 0 comes from both"):
        mt.read_all_sources(so.read_sources(str(tmp_path / "src.txt"), SCHEMA), PAR)
