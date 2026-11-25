#
# test_paramfile.py
#
# Reader for the shared parameter file (paramfile.read_params).
#

import os

import pytest

import _helpers as H
import paramfile as pf

GOOD = """# comment line
Ns      = 64   # trailing comment
Nt      = 16
Nc      = 3
rooting = 1/4
workers = 8

beta    = 7.054
nblocks = 20
"""


def write(tmp_path, text):
    path = tmp_path / "test.param"
    path.write_text(text)
    return str(path)


def test_reads_and_types(tmp_path):
    par = pf.read_params(write(tmp_path, GOOD))
    assert par == {"Ns": 64, "Nt": 16, "Nc": 3, "rooting": 0.25, "workers": 8, "beta": 7.054,
                   "nblocks": 20, "NfNc": 0.75}
    assert isinstance(par["Ns"], int) and isinstance(par["beta"], float)


def test_example_file_is_valid():
    pf.read_params(os.path.join(H.CODEDIR, "example.param"))


@pytest.mark.parametrize("text, msg", [
    (GOOD.replace("Nt      = 16\n", ""), r"missing parameters \['Nt'\]"),
    (GOOD + "Ns = 32\n", "set more than once"),
    (GOOD + "Nx = 4\n", "unknown parameter 'Nx'"),
    (GOOD.replace("Ns      = 64", "Ns = 64.5"), "not a valid int"),
    (GOOD + "beta 7.0\n", "expected 'key = value'"),
    (GOOD.replace("rooting = 1/4", "rooting = 1/x"), "not a valid number"),
    (GOOD.replace("rooting = 1/4", "rooting = 1/0"), "not a valid number"),
])
def test_bad_files(tmp_path, text, msg):
    with pytest.raises(ValueError, match=msg):
        pf.read_params(write(tmp_path, text))
