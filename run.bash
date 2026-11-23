#!/bin/bash

# This example shows you how to call this code on the example HotQCD
# configurations in str0 and str1. To check that the code gives the
# expected results, run the tests instead: python3 -m pytest testing

rm -rf flucdata

python3 make_table.py --densecode str0 str1 \
  --pattern "dens1*.*" --required-lines 26312 \
  --extra-pattern "dens2*.*" --extra-required-lines 8008 \
  --Ns 40 --Nt 8 --NfNc 0.75 --workers 4 \
  --out table_example.txt

python3 cumulants.py table_example.txt --beta 6.26 --Ns 40 --Nt 8 --nblocks 20
