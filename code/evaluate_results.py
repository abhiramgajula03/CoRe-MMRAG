#!/usr/bin/env python3
"""Evaluate one or more prediction CSVs produced by the project."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from core_mmrag import evaluate_dataframe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+", help="Prediction CSV files")
    ap.add_argument("--output", default="comparison_summary.csv")
    args = ap.parse_args()

    rows = []
    for csv in args.csvs:
        df = pd.read_csv(csv).fillna("")
        metrics = evaluate_dataframe(df)
        metrics["method"] = Path(csv).stem
        rows.append(metrics)
    out = pd.DataFrame(rows)
    cols = ["method"] + [c for c in out.columns if c != "method"]
    out = out[cols]
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
