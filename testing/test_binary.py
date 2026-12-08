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
    columns = {**mt.BINARY_COLUMNS, **mt.BINARY_LINEAR_COLUMNS}
    assert list(A) == list(columns)
    for label, col in columns.items():
        np.testing.assert_array_equal(A[label], (4/3) * kept[:, col])


def test_binary_linear_columns():
    # every linear-mu A-observable of formula6.txt, with AL<jik> in the column of AL<ijk> (d == u)
    names = list(mt.read_formula_txt(mt.A6_FORMULAS))
    assert list(mt.BINARY_LINEAR_COLUMNS) == names
    for name, col in mt.BINARY_LINEAR_COLUMNS.items():
        assert mt.BINARY_LINEAR_COLUMNS["AL" + name[3] + name[2] + name[4]] == col
    assert not set(mt.BINARY_LINEAR_COLUMNS.values()) & set(mt.BINARY_COLUMNS.values())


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


OLD_RESULTS = "/work/data/dclarke/electricCharge/oldCumulantMeasurements/nt16"


@pytest.mark.skipif(not (os.path.exists(REAL_BINARY) and os.path.isdir(OLD_RESULTS)),
                    reason="b7054 binary file / old nt16 results not available")
def test_real_binary_sixth_order_matches_old_results():
    # The old code computed each cumulant on 20 consecutive blocks of the binary's rows
    # (the tail trimmed) and quoted the mean and std/sqrt(20) of the block values; the
    # BLOCKS_* files hold the block values. Reproduce them from the AL... columns. The old
    # code worked in GMP; in double precision the sixth-order cancellation costs digits, so
    # agreement is asked to 1e-4 of the statistical error.
    import json
    from cumulants import determine_scaling_factor, eval_with, FORMULADIR
    Ns, Nt, NcNf, beta, nb = 64, 16, 0.75, 7.054, 20
    uds = json.load(open(os.path.join(FORMULADIR, "formulasXuds.json")))
    bqs = json.load(open(os.path.join(FORMULADIR, "formulasXBQS.json")))
    sixth = lambda k: sum(int(d) for d in k[-3:]) == 6

    A = mt.read_binary(REAL_BINARY, 4/3)
    L = len(A["A002"]) // nb
    params = {"V4": float(Ns**3 * Nt), "NcNf": NcNf}
    blocks = {k: [] for k in list(uds) + list(bqs) if sixth(k)}
    for i in range(nb):
        means = {k: v[i*L:(i+1)*L].mean() for k, v in A.items()}
        Z = {k: eval_with(f, dict(means, **params)) for k, f in uds.items()}
        for k in blocks:
            val = eval_with(uds[k], dict(means, **params)) if k in uds else eval_with(bqs[k], Z)
            blocks[k].append(determine_scaling_factor(k, NcNf, Nt) * float(val))

    def old_rows(name):
        with open(os.path.join(OLD_RESULTS, name)) as fh:
            return [line.split() for line in fh if line.strip() and abs(float(line.split()[-1]) - beta) < 1e-6]

    assert len(blocks) == 28 + 28
    for k, vals in blocks.items():
        vals = np.array(vals)
        kind = "uds" if "uds" in k else "BQS"
        (row,) = old_rows(f"X-{kind}-{k[-3:]}.nt16.txt")
        value, error = float(row[1]), float(row[2])
        assert abs(vals.mean() - value) < 1e-4 * error, k
        assert abs(vals.std(ddof=1) / np.sqrt(nb) - error) < 1e-4 * error, k
        name = f"BLOCKS_Xbar-BQS-{k[-3:]}-0.nt16.txt"
        if kind == "BQS" and os.path.exists(os.path.join(OLD_RESULTS, name)):
            old = np.array([float(r[1]) for r in old_rows(name)])
            np.testing.assert_allclose(vals, old, rtol=0, atol=1e-4 * error, err_msg=k)
