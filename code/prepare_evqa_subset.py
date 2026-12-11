#!/usr/bin/env python3
"""Create a deterministic Encyclopedic-VQA research subset.

The official E-VQA CSV contains one row per textual question and a
`dataset_image_ids` field that can reference up to five images. This script
keeps the original fields and creates a stable `id` column. Image paths are
resolved later by `build_e_vqa_triplet_manifest.py`.
"""
from __future__ import annotations
import argparse
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd


def parse_ids(value):
    if isinstance(value, list):
        return [str(x) for x in value]
    s = str(value).strip()
    if not s:
        return []
    try:
        x = json.loads(s)
        if isinstance(x, list):
            return [str(v) for v in x]
    except Exception:
        pass
    try:
        x = ast.literal_eval(s)
        if isinstance(x, (list, tuple)):
            return [str(v) for v in x]
    except Exception:
        pass
    # Conservative fallback: comma-separated ids.
    return [v.strip() for v in s.split(",") if v.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-two-hop", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv).copy()
    if args.exclude_two_hop and "question_type" in df.columns:
        df = df[df["question_type"].astype(str).str.lower() != "2_hop"].copy()

    if "wikipedia_url" not in df.columns:
        raise ValueError("Expected wikipedia_url column in official E-VQA CSV.")

    rng = np.random.default_rng(args.seed)
    if len(df) > args.n:
        # Group-aware sampling: take at most one question per URL first, then
        # fill the remainder randomly. This reduces concentration on one page.
        chosen = []
        used = set()
        for _, group in df.groupby("wikipedia_url", sort=True):
            idx = int(rng.choice(group.index.to_numpy()))
            chosen.append(idx)
            used.add(idx)
            if len(chosen) >= args.n:
                break
        if len(chosen) < args.n:
            remaining = [i for i in df.index if i not in used]
            remaining = rng.permutation(remaining).tolist()
            chosen.extend(remaining[: args.n - len(chosen)])
        df = df.loc[chosen].copy()

    df = df.reset_index(drop=True)
    df["id"] = df.index.astype(str)
    df["parsed_dataset_image_ids"] = df["dataset_image_ids"].apply(parse_ids) if "dataset_image_ids" in df.columns else "[]"
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(df)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
