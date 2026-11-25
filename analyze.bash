#!/bin/bash

# b7054 production analysis. Ns, Nt, Nc, rooting, workers, beta and nblocks come from b7054.param.

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Where the measurements live is listed in sources_b7054.txt.
python3 make_table.py sources_b7054.txt --param b7054.param --out table_b7054.txt

python3 cumulants.py table_b7054.txt --param b7054.param   # -> cumulants_Ns64Nt16b7054.txt

echo DONE
