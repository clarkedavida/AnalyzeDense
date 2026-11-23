# 
# findDifferences.py                                                               
# 
# D. Clarke
# 

from latqcdtools.base.utilities import * 
from latqcdtools.base.readWrite import *
from latqcdtools.statistics.statistics import *
from latqcdtools.base.printErrorBars import *

MAXORDER = 4

cumfiles = ls('freeze_out_obs.nt16/X-uds*.txt')

udsfiles = []
for f in cumfiles:
    digits = f.split('-')[2].split('.')[0]
    if len(digits)>3:
        continue 
    order = int(digits[0])+int(digits[1])+int(digits[2])
    if order<5 and order%2==0:
        udsfiles.append(f) 

for f in udsfiles:
    digits = f.split('-')[2].split('.')[0]
    Tnew, Xnew, Xenew, _ = readTable(f'flucdata/X_uds_{digits}_Ns64Nt16.txt') 
    T   , X   , Xe       = readTable(f)
    ind = find_nearest_idx(T,Tnew)
    q = gaudif(Xnew,Xenew,X[ind],Xe[ind])
    if q<0.05:
        print(f'X-uds-{digits}    {get_err_str(Xnew,Xenew):<13} {get_err_str(X[ind],Xe[ind]):<13} {round(q,4)}')
    
