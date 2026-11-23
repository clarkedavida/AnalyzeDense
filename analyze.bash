#!/bin/bash

# b7054 production analysis.
rm -rf flucdata

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# DenseCode measurements only. To also include the old binary measurements, add
#   --binary /work/data/dbollweg/nt16/binary_files/b7054/dens10.bin
python3 make_table.py --densecode /work/data/jishnu/b7054_measurements/_s* \
  --pattern "densl*.*" --required-lines 12000 \
  --extra-pattern "d1_densl*.*" --extra-required-lines 6000 \
  --Ns 64 --Nt 16 --NfNc 0.75 --workers 16 \
  --out table_b7054.txt

python3 cumulants.py table_b7054.txt --beta 7.054 --Ns 64 --Nt 16 --nblocks 20

echo DONE
