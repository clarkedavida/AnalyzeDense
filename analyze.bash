#!/bin/bash
#
# Production analysis for one ensemble:
#
#   ./analyze.bash b7054
#
# reads sources_b7054.txt (where the measurements are) and b7054.param (Ns, Nt, Nc,
# rooting, workers, beta, nblocks), and writes table_b7054.txt (with its cache
# table_b7054.cache.json) and cumulants_Ns<Ns>Nt<Nt>b<beta>.txt. The sources and
# parameter files of production runs are not tracked by git; start them from
# sources_example.txt and example.param.

set -e
tag=${1:?usage: $0 TAG   (reads sources_TAG.txt and TAG.param)}

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python3 make_table.py sources_${tag}.txt --param ${tag}.param --out table_${tag}.txt
python3 cumulants.py table_${tag}.txt --param ${tag}.param

echo DONE
