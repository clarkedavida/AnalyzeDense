#!/usr/bin/env python3
import os, glob, json, pickle, argparse
from collections import defaultdict

def merge_jsonl_to_pickle(jsonl_root: str, outpickle: str):
    by_stream = defaultdict(dict)
    paths = glob.glob(os.path.join(jsonl_root, "stream=*","composites.jsonl"))
    print(f"[INFO] Found {len(paths)} JSONL files under {jsonl_root}")
    for path in sorted(paths):
        stream = os.path.basename(os.path.dirname(path)).split("=",1)[1]
        seen = 0
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line: continue
                rec = json.loads(line)
                c = int(rec["config"])
                # last-writer-wins per stream file
                by_stream[stream][c] = rec
                seen += 1
        print(f"[OK] stream {stream}: loaded {seen} records from {path}")
    payload = {"vars": {"by_stream": by_stream}}
    with open(outpickle, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    n_pairs = sum(len(v) for v in by_stream.values())
    print(f"[DONE] wrote {n_pairs} (stream,config) entries → {outpickle}")

def main():
    ap = argparse.ArgumentParser(description="Merge per-stream JSONL into legacy pickle format.")
    ap.add_argument("--jsonl-root", required=True, help="Root containing stream=*/composites.jsonl")
    ap.add_argument("--outpickle", required=True, help="Output pickle path")
    args = ap.parse_args()
    merge_jsonl_to_pickle(args.jsonl_root, args.outpickle)

if __name__ == "__main__":
    main()

