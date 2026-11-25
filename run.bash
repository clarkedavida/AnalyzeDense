#!/bin/bash

# This example shows you how to call this code on the example HotQCD
# configurations in str0 and str1, which are listed in sources_example.txt.
# Ns, Nt, Nc, rooting, workers, beta and nblocks come from example.param.
# To check that the code gives the expected results, run the tests instead:
# python3 -m pytest testing

python3 make_table.py sources_example.txt --param example.param --out table_example.txt

python3 cumulants.py table_example.txt --param example.param   # -> cumulants_Ns40Nt8b6260.txt
