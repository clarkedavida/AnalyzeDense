#!/bin/bash

# This example shows you how to call this code.
rm -rf flucdata
python dataanalysis_fast.py --required-lines 26312 --Ns 40 --Nt 8 --workers 4 --outpickle test.pkl --required-lines 26312 --extra-required-lines 8008 --pattern "dens1*.*" --extra-pattern "dens2*.*"  str0 str1
python3 main_hisq_from_denseobs.py test.pkl \
  --beta 6.26 --Ns 40 --Nt 8 \
  --nblocks 20

echo
echo "If you find any differences in the following, the test has failed. I"
echo "found these differences:"
cd flucdata
for f in *.txt; do 
    diff ${f} ../flucdata.control/${f}
done

