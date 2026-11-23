rm -rf flucdata

echo "CALL DATA ANALYSIS"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python3 Dobs_compute_jsonl.py /work/data/jishnu/b7054_measurements/_s* --pattern "densl*.*" --required-lines 12000   --extra-pattern "d1_densl*.*" --extra-required-lines 6000   --Ns 64 --Nt 16 --NfNc 0.75   --streams-workers 4 --io-workers 8 --recompute  --export-jsonl shared_dobsjson/dobs_jsonl

python3 dobs_merge_jsonl_to_pickle.py  --jsonl-root shared_dobsjson/dobs_jsonl/ --outpickle Dobs_stream_allstream_new_b7054.pkl

python3 main_hisq_from_denseobs.py Dobs_stream_allstream_new_b7054.pkl \
  --beta 7.054 --Ns 64 --Nt 16 \
  --nblocks 20

echo DONE
