#
# conftest.py
#
# pytest setup: makes the AnalyzeDense scripts importable and provides a
# module-wide run of the full pipeline on the str0/str1 example data.
#

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _helpers as H  # noqa: E402  (also puts AnalyzeDense on sys.path)


@pytest.fixture(scope="session")
def pipeline_result(tmp_path_factory):
    for s in H.PIPE["streams"]:
        if not os.path.isdir(os.path.join(H.CODEDIR, s)):
            pytest.skip(f"example data directory {s}/ not found")
    return H.run_pipeline(str(tmp_path_factory.mktemp("pipeline")))
