#!/usr/bin/env python3
#
# make_reference.py
#
# Regenerates the reference values in testing/reference/. Run this ONLY after a
# change that is SUPPOSED to change the results (e.g. a physics fix). After a
# refactor, run the tests instead; they should pass without regenerating.
#
#   python3 testing/make_reference.py
#

import os
import json
import tempfile

import _helpers as H


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"[OK] wrote {path}")


def main():
    import Dobs_compute_jsonl as dc
    dump({"version": dc.VERSION, "values": H.synthetic_composites()}, H.COMPOSITES_REF)

    with tempfile.TemporaryDirectory() as tmp:
        res = H.run_pipeline(tmp)
    dump({"version": dc.VERSION, "settings": H.PIPE, **res}, H.PIPELINE_REF)


if __name__ == "__main__":
    main()
