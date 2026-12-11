#!/usr/bin/env python3
"""Extract a fixed positive+negative evidence pool from the official E-VQA KB JSON.

The official KB is a large JSON mapping Wikipedia URL -> entry. The script
streams it with ijson, keeping all positive URLs from the research subset and
sampling negatives with reservoir sampling.
"""
from __future__ import annotations
import argparse
import random
import ijson
import pandas as pd
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb-json", required=True)
    ap.add_argument("--subset-csv", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--pool-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    subset = pd.read_csv(args.subset_csv).fillna("")
    positives = set(str(x) for x in subset["wikipedia_url"].tolist() if str(x))
    target_negative = max(0, args.pool_size - len(positives))
    rng = random.Random(args.seed)

    positive_rows = []
    negative_reservoir = []
    negatives_seen = 0

    with open(args.kb_json, "rb") as f:
        for url, entry in ijson.kvitems(f, ""):
            url = str(url)
            title = str(entry.get("title", ""))
            sections = entry.get("section_texts") or []
            texts = [str(x).strip() for x in sections if str(x).strip()]
            text = "\n\n".join(texts)
            image_urls = entry.get("image_urls") or []
            image_url = str(image_urls[0]) if image_urls else ""
            if not text or not image_url:
                continue

            row = {
                "id": url,
                "title": title,
                "text": text,
                "image_url": image_url,
                "wikipedia_url": url,
            }
            if url in positives:
                positive_rows.append(row)
            elif target_negative > 0:
                negatives_seen += 1
                if len(negative_reservoir) < target_negative:
                    negative_reservoir.append(row)
                else:
                    j = rng.randrange(negatives_seen)
                    if j < target_negative:
                        negative_reservoir[j] = row

    rows = positive_rows + negative_reservoir
    out = pd.DataFrame(rows).drop_duplicates("wikipedia_url")
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(out)} KB entries to {args.output_csv}")
    print(f"Ground-truth URLs requested: {len(positives)}")
    print(f"Ground-truth URLs recovered: {sum(x in positives for x in out['wikipedia_url'].astype(str))}")


if __name__ == "__main__":
    main()
