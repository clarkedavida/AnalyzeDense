#!/bin/bash

# b7054 production analysis. Ns, Nt, Nc, rooting, workers and beta come from b7054.param.
rm -rf flucdata

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# DenseCode measurements only. To also include the old binary measurements, add
#   --binary /work/data/dbollweg/nt16/binary_files/b7054/dens10.bin
python3 make_table.py --densecode /work/data/jishnu/b7054_measurements/_s* \
  --pattern "densl*.*" --extra-pattern "d1_densl*.*" \
  --param b7054.param --out table_b7054.txt

python3 cumulants.py table_b7054.txt --param b7054.param --nblocks 20

echo DONE
