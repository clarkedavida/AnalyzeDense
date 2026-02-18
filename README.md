# AnalyzeDense
Python code to take output from C. Schmidt's DenseCode and convert it to Taylor coefficients for the QCD pressure. Implementation by [J. Goswami](https://github.com/jishnuxx). This code only works at zero net-baryon chemical potential.

## Getting started
This code has a mild dependence on the [AnalysisToolbox](https://github.com/LatticeQCD/AnalysisToolbox/tree/main), but that can be removed if you prefer. `run.bash` shows gives an example how to call the code. It uses example HotQCD configurations in `str0` and `str1` and compares the output with control values in `flucdata.control`.

## Higher-order cumulants
Right now some cumulants up to fourth order have been implemented. You can implement higher-order cumulants by modifying corresponding files in the `formulas` subdirectory. Composite operators formed from the cumulants can be computed by modifying `formulascomposite.json`, or by making your own composite formula `json` file.
