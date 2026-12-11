#!/usr/bin/env python3
"""Run parametric, always-retrieve, CoRe-lite and Adaptive CoRe on the same data.

For a Colab test, start with --limit 20 or --limit 50.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--retriever-id", default="google/siglip2-base-patch16-224")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--no-4bit", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    modes = ["parametric", "always_retrieve", "core_lite", "adaptive"]
    for mode in modes:
        out = outdir / f"{mode}.csv"
        cmd = [
            sys.executable,
            "-m",
            "core_mmrag",
            "--manifest", args.manifest,
            "--evidence", args.evidence,
            "--output", str(out),
            "--mode", mode,
            "--model-id", args.model_id,
            "--retriever-id", args.retriever_id,
            "--top-k", str(args.top_k),
            "--limit", str(args.limit),
            "--save-index-dir", str(outdir / "siglip_index"),
        ]
        if args.no_4bit:
            cmd.append("--no-4bit")
        print("\n$", " ".join(cmd))
        subprocess.run(cmd, check=True)

    comparison = [str(outdir / f"{m}.csv") for m in modes]
    subprocess.run([
        sys.executable, "-m", "evaluate_results", *comparison,
        "--output", str(outdir / "comparison_summary.csv")
    ], check=True)


if __name__ == "__main__":
    main()
