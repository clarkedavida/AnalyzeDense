#
# test_cache.py
#
# Incremental table update (make_table.Cache): a second run takes unchanged configs
# from the cache and gives the same table, and configs are read again exactly when
# their files change, a config or a D1-only file is added, a parameter the
# D-composites depend on changes, or --rebuild is given.
#

import os
import re
import json
import shutil

import pytest

import _helpers as H
import make_table as mt
import cumulants as cu


@pytest.fixture
def setup(tmp_path):
    """A copy of str0/ (so files can be changed), a sources file and a parameter file."""
    src = os.path.join(H.CODEDIR, "str0")
    if not os.path.isdir(src):
        pytest.skip("example data directory str0/ not found")
    shutil.copytree(src, tmp_path / "str0")
    (tmp_path / "src.txt").write_text("[densecode]\ndirs = str0\npattern = dens1*.*\nextra_pattern = dens2*.*\n")
    (tmp_path / "p.param").write_text("Ns = 40\nNt = 8\nNc = 3\nrooting = 1/4\nworkers = 2\n"
                                      "beta = 6.26\nnblocks = 20\n")
    return tmp_path


def run(tmp_path, capsys, *extra):
    """Run make_table.main → (configs taken from the cache, configs read, table)."""
    table = str(tmp_path / "table.txt")
    mt.main([str(tmp_path / "src.txt"), "--param", str(tmp_path / "p.param"), "--out", table, *extra])
    m = re.search(r"\((\d+) unchanged since the last run, (\d+) read\)", capsys.readouterr().out)
    return int(m.group(1)), int(m.group(2)), cu.read_table(table)


def same_table(t1, t2):
    assert t1[0] == t2[0]
    H.assert_dicts_close({n: v.tolist() for n, v in t1[1].items()},
                         {n: v.tolist() for n, v in t2[1].items()}, rtol=0)


def test_second_run_uses_cache(setup, capsys):
    assert run(setup, capsys)[:2] == (0, 10)
    assert os.path.exists(setup / "table.cache.json")
    cached, read, t2 = run(setup, capsys)
    assert (cached, read) == (10, 0)
    # the cached values give exactly the table of a full read
    same_table(t2, run(setup, capsys, "--rebuild")[2])


def test_changed_file_is_read_again(setup, capsys):
    run(setup, capsys)
    f = setup / "str0" / "dens2l408f21b6260m002025m0810a_000.6330"
    st = os.stat(f)
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert run(setup, capsys)[:2] == (9, 1)


def test_new_config_and_new_extra_file(setup, capsys):
    store = setup / "store"
    store.mkdir()
    for f in os.listdir(setup / "str0"):
        if f.endswith(".6390"):
            shutil.move(setup / "str0" / f, store / f)
    assert run(setup, capsys)[:2] == (0, 9)

    # main file of 6390 arrives: a new config
    main = "dens1l408f21b6260m002025m0810a_000.6390"
    shutil.copy2(store / main, setup / "str0" / main)       # copy2 keeps the old mtime
    cached, read, t = run(setup, capsys)
    assert (cached, read) == (9, 1) and len(t[0]) == 10

    # its D1-only file arrives later: 6390 must be read again with the extra noise vectors
    extra = "dens2l408f21b6260m002025m0810a_000.6390"
    shutil.copy2(store / extra, setup / "str0" / extra)
    cached, read, t = run(setup, capsys)
    assert (cached, read) == (9, 1)
    same_table(t, run(setup, capsys, "--rebuild")[2])


def test_removed_config_leaves_table_and_cache(setup, capsys):
    run(setup, capsys)
    for f in os.listdir(setup / "str0"):
        if f.endswith(".6300"):
            os.remove(setup / "str0" / f)
    cached, read, t = run(setup, capsys)
    assert (cached, read) == (9, 0) and ("000", 6300) not in t[0]
    with open(setup / "table.cache.json") as fh:
        assert "000 6300" not in json.load(fh)["configs"]


def test_parameter_change_rebuilds(setup, capsys):
    run(setup, capsys)
    p = setup / "p.param"
    p.write_text(p.read_text().replace("Ns = 40", "Ns = 32"))
    assert run(setup, capsys)[:2] == (0, 10)
    # workers and beta do not change the D-composites
    p.write_text(p.read_text().replace("workers = 2", "workers = 1").replace("6.26", "6.3"))
    assert run(setup, capsys)[:2] == (10, 0)


def test_unreadable_cache_reads_all(setup, capsys):
    run(setup, capsys)
    (setup / "table.cache.json").write_text("{not json")
    assert run(setup, capsys)[:2] == (0, 10)
