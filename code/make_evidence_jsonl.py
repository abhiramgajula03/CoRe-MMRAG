#!/usr/bin/env python3
"""Convert a downloaded evidence CSV into the JSONL consumed by core_mmrag.py."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--output-jsonl", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.input_csv).fillna("")
    needed = {"id", "title", "text", "image_path", "wikipedia_url"}
    if not needed.issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(needed - set(df.columns))}")
    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for r in df.itertuples(index=False):
            obj = {k: str(getattr(r, k)) for k in needed}
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"Wrote {len(df)} evidence records -> {args.output_jsonl}")


if __name__ == "__main__":
    main()
