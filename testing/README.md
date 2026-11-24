# testing

Tests that catch any change to AnalyzeDense results, e.g. after a refactor.

## Running

From `AnalyzeDense/`:

    python3 -m pytest testing

The run takes about 10 seconds. It needs `numpy`, `pandas` and `pytest`, plus the
example configurations in `str0/` and `str1/`.

## What is tested

| File | What it checks | Uses stored values? |
|---|---|---|
| `test_ustats.py` | Unbiased U-statistics (`_u_stat_single_power`, `_u_stat_mix`, `ObsunbProduct`), checked against a brute-force average over distinct noise vectors | no |
| `test_jackknife.py` | `jackknife_stats` and `block_jackknife_estimate`, checked against closed-form results | no |
| `test_composites.py` | `build_Dops` definitions, the cross-mass D1 joint U-statistics, and every output of `compute_composites` on fixed synthetic input | `reference/composites_synthetic.json` |
| `test_binary.py` | GMP binary reader in `make_table.py`, using a synthetic binary file. A comparison with the real b7054 `dens10.bin` and its C++-extracted table runs only where those files exist | no |
| `test_paramfile.py` | Reader for the shared parameter file: types, fractions such as `1/4`, comments, and errors for missing, repeated, unknown or malformed entries; also that `AnalyzeDense.param` itself is valid | no |
| `test_file_checks.py` | DenseCode completeness checks: damaged copies of one example configuration (truncated last line, missing or duplicated noise vector, missing operator, two main files) must be rejected | no |
| `test_pipeline_regression.py` | Full pipeline (`make_table.py` → `cumulants.py`) on `str0/` and `str1/`. Compares every per-config D-composite, every A-observable in the table, and every final cumulant and ratio (T, mean, error, beta) | `reference/pipeline_str01.json` |

Tolerances: synthetic composites rtol 1e-12, D and A values rtol 1e-10, flucdata rtol 1e-7.
The flucdata tolerance is looser because those files are printed with about 9
significant digits.

## Updating the reference values

Do this **only** when a change is supposed to alter the results, such as a
physics fix. Never do it just to make a refactor pass:

    python3 testing/make_reference.py

Commit the regenerated `reference/*.json` together with the change that caused it.
