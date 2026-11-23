#
# test_binary.py
#
# Reader for the old GMP binary files (make_table.read_binary).
#

import os
import struct

import numpy as np
import pytest

import make_table as mt

REAL_BINARY = "/work/data/dbollweg/nt16/binary_files/b7054/dens10.bin"
REAL_TABLE = "/work/data/jishnu/b7054_measurements/old_A4_table_rescaled.txt"


def encode_mpf(v: float) -> bytes:
    """Write v the way the old C++ code did: int exponent (limbs) + mpz_out_raw mantissa."""
    if v == 0.0:
        return struct.pack("<i", 0) + struct.pack(">i", 0)
    num, den = abs(v).as_integer_ratio()           # den is a power of 2
    d = den.bit_length() - 1
    q = -(-d // 64)                                  # ceil(d/64) limbs after the point
    Z = num << (64*q - d)
    nlimbs = (Z.bit_length() + 63) // 64
    nbytes = (Z.bit_length() + 7) // 8
    size = -nbytes if v < 0 else nbytes
    return struct.pack("<i", nlimbs - q) + struct.pack(">i", size) + Z.to_bytes(nbytes, "big")


def write_binary(path, rows):
    with open(path, "wb") as fh:
        for row in rows:
            fh.write(b"".join(encode_mpf(x) for x in row))


@pytest.mark.parametrize("v", [1.0, -1.0, 0.0, 3.5e-7, -2.25e12, 1/3, -123.456e-30, 7.0e40])
def test_mpf_roundtrip(v, tmp_path):
    raw = encode_mpf(v)
    expt = struct.unpack("<i", raw[:4])[0]
    size = struct.unpack(">i", raw[4:8])[0]
    mag = int.from_bytes(raw[8:], "big")
    assert mt._mpf_to_float(expt, mag, size < 0) == v


def test_read_binary(tmp_path):
    rng = np.random.default_rng(3)
    rows = rng.normal(scale=10.0, size=(4, mt.BINARY_NCOLS))
    rows[0, 0] = 1.0
    rows[2, 0] = 0.0            # rows with a zero first entry are skipped
    path = tmp_path / "fake.bin"
    write_binary(path, rows)
    with open(path, "ab") as fh:  # an incomplete trailing row is dropped
        fh.write(b"".join(encode_mpf(x) for x in rows[1, :50]))

    A = mt.read_binary(str(path), 4/3)
    kept = rows[[0, 1, 3]]
    assert list(A) == list(mt.BINARY_COLUMNS)
    for label, col in mt.BINARY_COLUMNS.items():
        np.testing.assert_array_equal(A[label], (4/3) * kept[:, col])


@pytest.mark.skipif(not (os.path.exists(REAL_BINARY) and os.path.exists(REAL_TABLE)),
                    reason="b7054 binary file / C++-extracted table not available")
def test_real_binary_matches_cpp_extraction():
    # The C++ tool printed 30 digits that were parsed back, so allow ~1 ulp.
    A = mt.read_binary(REAL_BINARY, 4/3)
    labels = open(REAL_TABLE).readline()[1:].split()
    ref = np.loadtxt(REAL_TABLE)
    assert len(A["A002"]) == ref.shape[0]
    for j, label in enumerate(labels):
        np.testing.assert_allclose(A[label], ref[:, j], rtol=4e-16, atol=0)
