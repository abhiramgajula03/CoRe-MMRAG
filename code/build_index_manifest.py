#!/usr/bin/env python3
"""
Create a student-scale evidence JSONL from a simple CSV manifest.

Expected input CSV columns:
  id,title,text,image_path,wikipedia_url
"""
from __future__ import annotations
import argparse
import pandas as pd
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_csv', required=True)
    ap.add_argument('--output_jsonl', required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.input_csv).fillna('')
    required = {'title', 'text', 'image_path'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    with open(args.output_jsonl, 'w', encoding='utf-8') as f:
        for i, row in df.iterrows():
            obj = {
                'id': str(row.get('id') or row.get('wikipedia_url') or i),
                'title': str(row['title']),
                'text': str(row['text']),
                'image_path': str(row['image_path']),
                'wikipedia_url': str(row.get('wikipedia_url', '')),
            }
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    print(f'Wrote {len(df)} evidence entries to {args.output_jsonl}')

if __name__ == '__main__':
    main()
