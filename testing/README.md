# testing

Tests that catch any change to AnalyzeDense results, e.g. after a refactor.

## Running

From `AnalyzeDense/`:

    python3 -m pytest testing

The run takes about 10 seconds. It needs `numpy`, `pandas`, `pytest` and `latqcdtools` (AnalysisToolbox), plus the
example configurations in `str0/` and `str1/`.

## What is tested

| File | What it checks | Uses stored values? |
|---|---|---|
| `test_ustats.py` | Unbiased U-statistics (`_u_stat_single_power`, `_u_stat_mix`, `ObsunbProduct`), checked against a brute-force average over distinct noise vectors | no |
| `test_composites.py` | `build_Dops` definitions, the cross-mass D1 joint U-statistics, and every output of `compute_composites` on fixed synthetic input | `reference/composites_synthetic.json` |
| `test_binary.py` | GMP binary reader in `make_table.py`, using a synthetic binary file. A comparison with the real b7054 `dens10.bin` and its C++-extracted table runs only where those files exist | no |
| `test_paramfile.py` | Reader for the shared parameter file: types, fractions such as `1/4`, comments, and errors for missing, repeated, unknown or malformed entries; also that `example.param` itself is valid | no |
| `test_sources.py` | Sources file reader (sections, continuation lines, relative paths and globs, errors) and combining sources: two DenseCode sections with different file patterns, binary + DenseCode, and the same configuration listed twice | no |
| `test_cache.py` | Incremental update: a second run takes every config from the cache and gives the same table as `--rebuild`; changed files, new configs, late D1-only files, removed configs, parameter changes and an unreadable cache are handled | no |
| `test_simulateqcd.py` | SIMULATeQCD reader: an example configuration rewritten in SIMULATeQCD's format gives exactly the D-composites of the DenseCode files; header mismatches (Lattice, beta, conf_nr), unfinished files, a missing mass, `.collected` files and stream names | no |
| `test_file_checks.py` | DenseCode completeness checks: damaged copies of one example configuration (truncated last line, missing or duplicated noise vector, missing operator, two main files) must be rejected | no |
| `test_sixth_order.py` | Sixth-order (linear-μ) chain: the general U-statistic against brute force (up to 6 factors); on synthetic C-symmetric ensembles with exactly known D<sub>n</sub>, every sixth-order uds and BQS cumulant from `linear_composites` → `formula6.txt` → the JSON formulas equals the Taylor coefficient of ln⟨exp(Σ D<sub>n</sub> μ<sup>n</sup>/n!)⟩, computed with power series; missing traces give NaN, and tables without them skip those cumulants | no |
| `test_pipeline_regression.py` | Full pipeline (`make_table.py` → `cumulants.py`) on `str0/` and `str1/`. Compares every per-config D-composite, every A-observable in the table, and every final cumulant and ratio (T, mean, error, beta) | `reference/pipeline_str01.json` |

Tolerances: synthetic composites rtol 1e-12, D and A values rtol 1e-10, cumulants rtol 1e-7.
The cumulants tolerance is looser because that table is printed with about 9
significant digits.

## Updating the reference values

Do this **only** when a change is supposed to alter the results, such as a
physics fix. Never do it just to make a refactor pass:

    python3 testing/make_reference.py

Commit the regenerated `reference/*.json` together with the change that caused it.
