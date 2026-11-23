#
# test_pipeline_regression.py
#
# End-to-end regression test: runs the analyze.bash pipeline on the example
# configurations in str0/ and str1/ and compares
#   (1) every per-config D-observable written to JSONL, and
#   (2) every final cumulant / ratio (T, mean, error, beta) in flucdata/
# with the values stored in reference/pipeline_str01.json.
#

import _helpers as H

# JSONL values are written at full double precision. flucdata files are printed
# with about 9 significant digits.
RTOL_JSONL = 1e-10
RTOL_FLUC = 1e-7


def test_jsonl_matches_reference(pipeline_result):
    ref = H.load_json(H.PIPELINE_REF)
    H.assert_dicts_close(pipeline_result["jsonl"], ref["jsonl"], rtol=RTOL_JSONL)


def test_flucdata_matches_reference(pipeline_result):
    ref = H.load_json(H.PIPELINE_REF)
    H.assert_dicts_close(pipeline_result["fluc"], ref["fluc"], rtol=RTOL_FLUC)


def test_expected_sample_count(pipeline_result):
    # 10 configs in each of the 2 example streams
    assert len(pipeline_result["jsonl"]) == 20
