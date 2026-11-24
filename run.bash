#!/bin/bash

# This example shows you how to call this code on the example HotQCD
# configurations in str0 and str1. Ns, Nt, Nc, rooting, workers, beta and nblocks come from
# AnalyzeDense.param. To check that the code gives the expected results, run
# the tests instead: python3 -m pytest testing

python3 make_table.py --densecode str0 str1 \
  --pattern "dens1*.*" --extra-pattern "dens2*.*" \
  --out table_example.txt

python3 cumulants.py table_example.txt   # -> cumulants_Ns40Nt8b6260.txt
