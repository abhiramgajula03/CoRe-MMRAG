#!/usr/bin/env python3
"""Download the first Wikipedia image for each evidence entry."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
from urllib.parse import urlparse
import requests
import pandas as pd
from tqdm.auto import tqdm


def safe_name(url: str) -> str:
    parsed = urlparse(url)
    ext = Path(parsed.path).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ".jpg"
    return hashlib.sha1(url.encode("utf-8")).hexdigest() + ext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--timeout", type=int, default=30)
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv).fillna("")
    outdir = Path(args.image_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []

    session = requests.Session()
    session.headers.update({"User-Agent": "student-mmrag-research/1.0"})

    for r in tqdm(df.itertuples(index=False), total=len(df), desc="Downloading evidence"):
        url = str(getattr(r, "image_url", ""))
        if not url:
            continue
        path = outdir / safe_name(url)
        try:
            if not path.exists():
                resp = session.get(url, timeout=args.timeout)
                resp.raise_for_status()
                path.write_bytes(resp.content)
            row = dict(zip(df.columns, list(r)))
            row["image_path"] = str(path.resolve())
            rows.append(row)
        except Exception as exc:
            print(f"[WARN] {url}: {exc}")

    out = pd.DataFrame(rows)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(out)} downloadable evidence entries -> {args.output_csv}")


if __name__ == "__main__":
    main()
