# AnalyzeDense
Python code to take output from C. Schmidt's DenseCode and convert it to Taylor coefficients for the QCD pressure. Implementation by [J. Goswami](https://github.com/jishnuxx). This code only works at zero net-baryon chemical potential.

## Getting started
The analysis has two steps:

1. `make_table.py` reads the measurements and writes one table with a row per configuration and a column per A-observable. Where the measurements live is listed in a sources file, e.g. `python3 make_table.py sources_example.txt --param example.param --out table_example.txt`. Each `[type]` section of that file is one location: `[binary]` for an old GMP binary file such as `dens10.bin`, `[densecode]` for DenseCode stream directories and `[simulateqcd]` for SIMULATeQCD ones (`main_taylorMeasurement`), each with its own `pattern` and `extra_pattern`, and `stream = dir` when the file names hold no stream number. A type can appear any number of times, and the rows of all sections are combined; a configuration listed in two sections is an error. See `sources.py` for the format and `sources_example.txt` for an example. A new measurement format needs one reader function and one entry in `SOURCE_TYPES` in `make_table.py`. Each run rewrites the table from the sources as they are listed now, but only reads DenseCode configurations that are new or whose files changed (added, removed, rewritten or replaced files). The D-composites of the others come from a cache next to the table, e.g. `table_b7054.cache.json`. The cache is discarded automatically when the code version or `Ns`, `Nt`, `Nc` or `rooting` change, and `--rebuild` ignores it. Editing `formulas/formula.txt` needs no rebuild, because the A-observables are always recomputed from the cached D-composites.
2. `cumulants.py` reads that table and computes the uds and BQS cumulants and the composite observables with a block jackknife, and writes them to one table: a row `name value error` per observable, with Ns, Nt, beta, T and nblocks in the header. The default output file is `cumulants_Ns<Ns>Nt<Nt>b<beta>.txt` (e.g. `cumulants_Ns40Nt8b6260.txt`), or pass `--out FILE`. Each run overwrites its output.

Both scripts read the run parameters `Ns`, `Nt`, `Nc`, `rooting`, `workers`, `beta` and `nblocks` (jackknife blocks; 1 = delete-1) from the parameter file given with `--param`; `example.param` is an example.

`run.bash` shows how to call both on the example HotQCD configurations in `str0` and `str1`. For a production run, copy `sources_example.txt` to `sources_<tag>.txt` and `example.param` to `<tag>.param`, edit them, and run `./analyze.bash <tag>`, e.g. `./analyze.bash b7054`. These production files are not tracked by git, only the examples are. It needs numpy, pandas and the [AnalysisToolbox](https://github.com/LatticeQCD/AnalysisToolbox) (`latqcdtools`).

## Testing
To check that the code still gives the expected results (e.g. after refactoring), run `python3 -m pytest testing` from this directory. See `testing/README.md` for details.

## Higher-order cumulants
Right now some cumulants up to fourth order have been implemented. You can implement higher-order cumulants by modifying the files in the `formulas` subdirectory: `formula.txt` (A-observables in terms of D-composites, used by `make_table.py`), `formulasXuds.json` and `formulasXBQS.json` (cumulants, used by `cumulants.py`). Composite operators formed from the cumulants can be computed by modifying `formulas/formulascomposite.json`, or by passing your own composite formula `json` file to `cumulants.py --formulas`.
