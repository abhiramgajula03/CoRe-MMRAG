#!/usr/bin/env python3
"""Build and save the SigLIP2 + FAISS evidence index."""
from __future__ import annotations
import argparse
from core_mmrag import load_evidence_jsonl, SigLIP2Retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required=True, help="Evidence JSONL")
    ap.add_argument("--out-dir", required=True, help="Output index directory")
    ap.add_argument("--model-id", default="google/siglip2-base-patch16-224")
    ap.add_argument("--image-batch-size", type=int, default=16)
    ap.add_argument("--text-batch-size", type=int, default=32)
    args = ap.parse_args()

    entries = load_evidence_jsonl(args.evidence)
    retriever = SigLIP2Retriever(args.model_id)
    retriever.build_index(entries, args.image_batch_size, args.text_batch_size)
    retriever.save(args.out_dir)
    print(f"Saved index to {args.out_dir}")


if __name__ == "__main__":
    main()
