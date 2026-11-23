# testing

Tests that catch any change to AnalyzeDense results, e.g. after a refactor.

## Running

From `AnalyzeDense/`:

    python3 -m pytest testing

The run takes about 10 seconds. It needs `numpy`, `pandas`, `pytest` and
`latqcdtools`, plus the example configurations in `str0/` and `str1/`.

## What is tested

| File | What it checks | Uses stored values? |
|---|---|---|
| `test_ustats.py` | Unbiased U-statistics (`_u_stat_single_power`, `_u_stat_mix`, `ObsunbProduct`), checked against a brute-force average over distinct noise vectors | no |
| `test_jackknife.py` | `jackknife_stats` and `block_jackknife_estimate`, checked against closed-form results | no |
| `test_composites.py` | `build_Dops` definitions, the cross-mass D1 joint U-statistics, and every output of `compute_composites` on fixed synthetic input | `reference/composites_synthetic.json` |
| `test_pipeline_regression.py` | Full `analyze.bash` pipeline (`Dobs_compute_jsonl.py` → `dobs_merge_jsonl_to_pickle.py` → `main_hisq_from_denseobs.py`) on `str0/` and `str1/`. Compares every per-config D-observable and every final cumulant and ratio (T, mean, error, beta) | `reference/pipeline_str01.json` |

Tolerances: synthetic composites rtol 1e-12, JSONL rtol 1e-10, flucdata rtol 1e-7.
The flucdata tolerance is looser because those files are printed with about 9
significant digits.

## Updating the reference values

Do this **only** when a change is supposed to alter the results, such as a
physics fix. Never do it just to make a refactor pass:

    python3 testing/make_reference.py

Commit the regenerated `reference/*.json` together with the change that caused it.
