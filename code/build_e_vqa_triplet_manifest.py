#!/usr/bin/env python3
"""Resolve E-VQA dataset image ids against downloaded image roots.

Usage:
  python build_e_vqa_triplet_manifest.py \
      --subset-csv data/evqa_subset.csv \
      --image-index data/image_files.csv \
      --output-csv data/evqa_manifest.csv

The image index should contain:
  dataset_name,dataset_image_id,image_path

Build it with `build_image_file_index.py`.
"""
from __future__ import annotations
import argparse
import ast
import json
from pathlib import Path
import pandas as pd


def parse_ids(value):
    s = str(value).strip()
    if not s:
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            x = parser(s)
            if isinstance(x, (list, tuple)):
                return [str(v) for v in x]
        except Exception:
            pass
    return [x.strip() for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset-csv", required=True)
    ap.add_argument("--image-index", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--one-image-only", action="store_true")
    args = ap.parse_args()

    subset = pd.read_csv(args.subset_csv).fillna("")
    idx = pd.read_csv(args.image_index).fillna("")
    needed = {"dataset_name", "dataset_image_id", "image_path"}
    if not needed.issubset(idx.columns):
        raise ValueError(f"Image index needs {sorted(needed)}")
    lookup = {(str(r.dataset_name), str(r.dataset_image_id)): str(r.image_path) for r in idx.itertuples()}

    rows = []
    for _, r in subset.iterrows():
        ids = parse_ids(r.get("dataset_image_ids", "[]"))
        dataset_name = str(r.get("dataset_name", ""))
        selected = []
        for image_id in ids:
            p = lookup.get((dataset_name, image_id), "")
            if p:
                selected.append((image_id, p))
                if args.one_image_only:
                    break
        if not selected:
            continue
        for image_id, image_path in selected:
            out = r.to_dict()
            out["triplet_image_id"] = image_id
            out["image_path"] = image_path
            rows.append(out)

    out = pd.DataFrame(rows).reset_index(drop=True)
    out["triplet_id"] = out.index.astype(str)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(out)} image-question triplets to {args.output_csv}")


if __name__ == "__main__":
    main()
