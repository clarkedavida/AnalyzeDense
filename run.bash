#!/bin/bash

# This example shows you how to call this code on the example HotQCD
# configurations in str0 and str1. To check that the code gives the
# expected results, run the tests instead: python3 -m pytest testing

rm -rf flucdata example_dobsjson

python3 Dobs_compute_jsonl.py str0 str1 \
  --pattern "dens1*.*" --required-lines 26312 \
  --extra-pattern "dens2*.*" --extra-required-lines 8008 \
  --Ns 40 --Nt 8 --NfNc 0.75 \
  --io-workers 4 --export-jsonl example_dobsjson

python3 dobs_merge_jsonl_to_pickle.py --jsonl-root example_dobsjson --outpickle test.pkl

python3 main_hisq_from_denseobs.py test.pkl \
  --beta 6.26 --Ns 40 --Nt 8 \
  --nblocks 20
