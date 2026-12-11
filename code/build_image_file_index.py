#!/usr/bin/env python3
"""Recursively index downloaded E-VQA images.

The official E-VQA project provides images separately. Because layouts vary
between downloads, this script scans your local roots and writes a simple CSV
that maps basename -> dataset name -> image path.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def infer_dataset_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    parts = [p.lower() for p in rel.parts]
    if any("landmark" in p for p in parts):
        return "landmarks"
    if any("inat" in p or "naturalist" in p for p in parts):
        return "inat"
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True, help="Image root; repeat for multiple roots")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    rows = []
    for root_str in args.root:
        root = Path(root_str)
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            rows.append({
                "dataset_name": infer_dataset_name(path, root),
                "dataset_image_id": path.stem,
                "image_path": str(path.resolve()),
            })

    if not rows:
        raise SystemExit("No image files found.")
    out = pd.DataFrame(rows).drop_duplicates(["dataset_name", "dataset_image_id"])
    out.to_csv(args.output, index=False)
    print(f"Indexed {len(out)} images -> {args.output}")


if __name__ == "__main__":
    main()
