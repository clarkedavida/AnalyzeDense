#
# test_file_checks.py
#
# Completeness checks on DenseCode files (make_table.read_txt_to_df,
# check_complete, read_config). Each test damages a copy of one example
# configuration and checks that it is rejected with a useful message.
#

import os
import glob
import shutil

import pytest

import _helpers as H
import make_table as mt

MAIN = glob.glob(os.path.join(H.CODEDIR, "str0", "dens1*.6300"))
EXTRA = glob.glob(os.path.join(H.CODEDIR, "str0", "dens2*.6300"))
pytestmark = pytest.mark.skipif(not (MAIN and EXTRA), reason="example data str0/ not found")


@pytest.fixture
def cfg(tmp_path):
    """Copies of the main and extra file of str0 config 6300."""
    main = tmp_path / os.path.basename(MAIN[0])
    extra = tmp_path / os.path.basename(EXTRA[0])
    shutil.copy(MAIN[0], main)
    shutil.copy(EXTRA[0], extra)
    return main, extra


def lines(path):
    return path.read_text().splitlines(keepends=True)


def read(cfg):
    return mt.read_config([str(p) for p in cfg], H.PIPE["extra_pattern"])


def test_intact_config_reads(cfg):
    R = read(cfg)
    assert len(R["r1_ll_sh"]) == 506 and len(R["r2_ss"]) == 506
    assert len(R["r1_ll_ind"]) == 2002 and len(R["r1_ss_ind"]) == 2002


def test_truncated_last_line(cfg):
    main, _ = cfg
    main.write_text(main.read_text()[:-20])
    with pytest.raises(ValueError, match="newline"):
        read(cfg)


def test_garbage_real_part(cfg):
    """Re column overwritten by one huge constant (seen in some b7010 files): cancels in D2, D4."""
    main, _ = cfg
    out = []
    for ln in lines(main):
        f = ln.split()
        f[3] = "1.1552875859220914e+128"
        out.append(" ".join(f) + "\n")
    main.write_text("".join(out))
    with pytest.raises(ValueError, match="exceed"):
        read(cfg)


def test_missing_noise_vector(cfg):
    main, _ = cfg
    main.write_text("".join(lines(main)[:-1]))   # drops opid 7812, strange mass, vector 505
    with pytest.raises(ValueError, match="different numbers of noise vectors"):
        read(cfg)


def test_duplicated_noise_vector(cfg):
    _, extra = cfg
    L = lines(extra)
    extra.write_text("".join(L[:5] + [L[3]] + L[5:]))   # opid 1 vector 3 written twice
    with pytest.raises(ValueError, match="duplicates"):
        read(cfg)


def test_whole_block_missing(cfg):
    _, extra = cfg
    extra.write_text("".join(l for l in lines(extra) if l.split()[0] != "2"))
    with pytest.raises(ValueError, match=r"missing opids \[2\]"):
        read(cfg)


def test_second_main_file(cfg, tmp_path):
    main, extra = cfg
    copy = tmp_path / (main.name.replace("dens1", "dens1x"))
    shutil.copy(main, copy)
    with pytest.raises(ValueError, match="exactly one main run"):
        mt.read_config([str(main), str(copy), str(extra)], H.PIPE["extra_pattern"])


def test_extra_file_optional(cfg):
    main, _ = cfg
    R = mt.read_config([str(main)], H.PIPE["extra_pattern"])
    assert len(R["r1_ll_ind"]) == 0 and len(R["r1_ll"]) == 506


def test_appended_complete_line_is_ignored(cfg):
    """A '✓ ...: COMPLETE (N rows)' line after N complete rows is dropped."""
    main, _ = cfg
    ref = read(cfg)
    n = len(lines(main))
    with open(main, "a") as fh:
        fh.write(f"✓ run_x_000.6300: COMPLETE ({n} rows)\n")
    R = read(cfg)
    for k in ref:
        assert (R[k] == ref[k]).all(), k


@pytest.mark.parametrize("line", [
    "✓ run_x_000.6300: COMPLETE ({wrong} rows)\n",       # row count does not match
    "✗ run_x_000.6300: INCOMPLETE ({n} rows, expected 18216)\n",
])
def test_other_appended_lines_still_fail(cfg, line):
    main, _ = cfg
    n = len(lines(main))
    with open(main, "a") as fh:
        fh.write(line.format(n=n, wrong=n + 1))
    with pytest.raises(ValueError):
        read(cfg)
