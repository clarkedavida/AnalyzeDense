#
# test_pipeline_regression.py
#
# End-to-end regression test: runs make_table.py → cumulants.py on the example
# configurations in str0/ and str1/ and compares
#   (1) every per-config D-composite,
#   (2) every A-observable in the table (against A computed from the reference
#       D-composites with formulas/formula.txt), and
#   (3) every final cumulant / ratio (value, error, and the T and beta labels)
#       in the table written by cumulants.py
# with the values stored in reference/pipeline_str01.json.
#

import _helpers as H

# D and A values are kept at full double precision. The cumulants table is printed
# with about 9 significant digits.
RTOL_D = 1e-10
RTOL_FLUC = 1e-7


def test_D_composites_match_reference(pipeline_result):
    ref = H.load_json(H.PIPELINE_REF)
    H.assert_dicts_close(pipeline_result["jsonl"], ref["jsonl"], rtol=RTOL_D)


def test_table_matches_reference(pipeline_result):
    ref = H.load_json(H.PIPELINE_REF)
    keys, A_ref = H.A_from_D(ref["jsonl"])
    assert pipeline_result["table"]["keys"] == keys
    H.assert_dicts_close(pipeline_result["table"]["A"], {n: v.tolist() for n, v in A_ref.items()},
                         rtol=RTOL_D)


def test_flucdata_matches_reference(pipeline_result):
    ref = H.load_json(H.PIPELINE_REF)
    H.assert_dicts_close(pipeline_result["fluc"], ref["fluc"], rtol=RTOL_FLUC)


def test_expected_sample_count(pipeline_result):
    # 10 configs in each of the 2 example streams
    assert len(pipeline_result["jsonl"]) == 20
    assert len(pipeline_result["table"]["keys"]) == 20
