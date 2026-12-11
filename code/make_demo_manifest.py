#!/usr/bin/env python3
"""Create a tiny demo evidence/QA set from local images.

This does not download data. It converts user-provided rows into the formats
expected by the research pipeline. Use it for smoke testing before benchmark runs.
"""
from __future__ import annotations
import argparse
import json
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help='question,answer,image_path,title,text')
    ap.add_argument('--manifest', default='demo_manifest.csv')
    ap.add_argument('--evidence', default='demo_evidence.jsonl')
    args = ap.parse_args()

    rows = []
    with open(args.csv, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rows.append(row)

    with open(args.manifest, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['id','question','answer','image_path','wikipedia_url'])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({
                'id': str(i),
                'question': row['question'],
                'answer': row['answer'],
                'image_path': row['image_path'],
                'wikipedia_url': row.get('wikipedia_url', ''),
            })

    with open(args.evidence, 'w', encoding='utf-8') as f:
        for i, row in enumerate(rows):
            obj = {
                'id': str(i),
                'title': row.get('title', f'Entry {i}'),
                'text': row.get('text', ''),
                'image_path': row['image_path'],
                'wikipedia_url': row.get('wikipedia_url', ''),
            }
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    print(f'Created {args.manifest} and {args.evidence}')

if __name__ == '__main__':
    main()
