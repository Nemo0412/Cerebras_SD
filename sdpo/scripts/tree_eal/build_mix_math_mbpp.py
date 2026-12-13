#!/usr/bin/env python3
"""Append regenerated MATH-500 and MBPP rows to the existing 40k mix."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def read_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-mix", required=True)
    p.add_argument("--math-regen", required=True)
    p.add_argument("--mbpp-regen", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    base = read_jsonl(args.base_mix)
    extra = []
    for path, source in ((args.math_regen, "math500"), (args.mbpp_regen, "mbpp")):
        for row in read_jsonl(path):
            extra.append({
                "id": row["id"],
                "conversations": row["conversations"],
                "source": row.get("source") or source,
            })
    mix = base + extra
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for row in mix:
            f.write(json.dumps({
                "id": row["id"],
                "conversations": row["conversations"],
                "source": row.get("source", ""),
            }, ensure_ascii=False) + "\n")
    ctr = collections.Counter(row.get("source", "") for row in mix)
    meta = {
        "path": str(out),
        "n": len(mix),
        "sources": dict(ctr),
        "base_mix": args.base_mix,
        "math_regen": args.math_regen,
        "mbpp_regen": args.mbpp_regen,
    }
    meta_path = out.with_suffix(".meta.json")
    json.dump(meta, open(meta_path, "w"), indent=2)
    print("[mix]", meta, flush=True)


if __name__ == "__main__":
    main()
