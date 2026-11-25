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
                            "pattern": "dens1*.*", "extra_pattern": "dens2*.*", "stream": "file"}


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


def test_same_config_in_two_sections_is_an_error(tmp_path, renamed_str1):
    path = write(tmp_path / "src.txt", f"""
[densecode a]
dirs = {H.CODEDIR}/str1
pattern = dens1*.*
extra_pattern = dens2*.*

[densecode b]
dirs = {renamed_str1}
pattern = mdens1*.*
extra_pattern = xdens2*.*
""")
    with pytest.raises(ValueError, match=r"comes from both \[densecode a\].*\[densecode b\]"):
        mt.read_all_sources(so.read_sources(path, SCHEMA), PAR)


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
    assert list(A) == list(mt.BINARY_COLUMNS)          # only A-observables common to all
    col = mt.BINARY_COLUMNS["A002"]
    np.testing.assert_array_equal(A["A002"][:5], np.r_[4/3 * rows[:, col], rows[:2, col]])

    # two binaries with the default stream name collide
    write(tmp_path / "src.txt", "[binary]\npath = a.bin\n[binary]\npath = b.bin\n")
    with pytest.raises(ValueError, match="oldbin config 0 comes from both"):
        mt.read_all_sources(so.read_sources(str(tmp_path / "src.txt"), SCHEMA), PAR)
