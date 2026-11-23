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
    import make_table as mt
    dump({"version": mt.VERSION, "values": H.synthetic_composites()}, H.COMPOSITES_REF)

    with tempfile.TemporaryDirectory() as tmp:
        res = H.run_pipeline(tmp)
    # "jsonl" holds the per-config D-composites (the name dates from the old JSONL step).
    dump({"version": mt.VERSION, "settings": H.PIPE, "jsonl": res["jsonl"], "fluc": res["fluc"]},
         H.PIPELINE_REF)


if __name__ == "__main__":
    main()
