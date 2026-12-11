#!/usr/bin/env python3
"""Run four comparable student-scale baselines on the same manifest.

Modes:
  parametric        internal answer only
  always_retrieve   retrieve top-k, always use external answer
  core_lite         internal + external + always reconcile when they disagree
  adaptive          proposed adaptive evidence gate
"""
from __future__ import annotations
import argparse
import json
import time
from dataclasses import asdict
import pandas as pd

from student_core_mmrag import (
    QwenVL, SigLIPRetriever, AdaptiveCore, load_knowledge_jsonl,
    load_rgb, same_answer, QAResult, minmax
)


def run_mode(manifest, evidence, mode, output, model_id, retriever_id, top_k, load_4bit=True):
    df = pd.read_csv(manifest).fillna('')
    evidence_items = load_knowledge_jsonl(evidence)
    qwen = QwenVL(model_id=model_id, load_in_4bit=load_4bit)
    retriever = None
    if mode != 'parametric':
        retriever = SigLIPRetriever(retriever_id)
        retriever.build_index(evidence_items)

    rows = []
    for idx, row in df.iterrows():
        start = time.perf_counter()
        row_id = str(row.get('id') or idx)
        if mode == 'adaptive':
            pipe = AdaptiveCore(qwen, retriever, top_k=top_k)
            result = pipe.predict(row_id, str(row['image_path']), str(row['question']), str(row['answer']))
            result.route = 'adaptive'
            rows.append(asdict(result))
            continue
        image = load_rgb(str(row['image_path']))
        internal = qwen.answer_with_confidence(str(row['question']), image)
        calls = 1
        route = mode
        external_answer = ''
        ext_conf = 0.0
        selected_id = ''
        selected_title = ''
        retrieval_score = 0.0
        retrieval_margin = 0.0
        used_rec = False

        if mode == 'parametric':
            final = internal['answer']
        else:
            candidates = retriever.search(image, k=top_k)
            joint = retriever.joint_scores(image, str(row['question']), candidates)
            best = joint[0]
            selected_id = best[0].id
            selected_title = best[0].title
            retrieval_score = float(best[1])
            retrieval_margin = float(best[1] - (joint[1][1] if len(joint) > 1 else best[1]))
            external = qwen.external_answer(str(row['question']), image, best[0])
            calls += 1
            external_answer = external['answer']
            ext_conf = external['confidence']
            if mode == 'always_retrieve':
                final = external_answer
            elif mode == 'core_lite':
                if same_answer(internal['answer'], external_answer):
                    final = internal['answer']
                else:
                    rec = qwen.reconcile(
                        str(row['question']), image, best[0], internal['answer'], external_answer,
                        internal['confidence'], ext_conf)
                    final = rec['answer']
                    calls += 1
                    used_rec = True
        rows.append({
            'row_id': row_id,
            'question': str(row['question']),
            'gold_answer': str(row['answer']),
            'internal_answer': internal['answer'],
            'external_answer': external_answer,
            'final_answer': final,
            'internal_confidence': internal['confidence'],
            'external_confidence': ext_conf,
            'retrieval_score': retrieval_score,
            'retrieval_margin': retrieval_margin,
            'route': route,
            'selected_id': selected_id,
            'selected_title': selected_title,
            'used_reconciliation': used_rec,
            'model_calls': calls,
            'latency_sec': time.perf_counter() - start,
        })

    out = pd.DataFrame(rows)
    out.to_csv(output, index=False)
    print(f'Wrote {len(out)} rows to {output}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--evidence', required=True)
    ap.add_argument('--mode', required=True, choices=['parametric','always_retrieve','core_lite','adaptive'])
    ap.add_argument('--output', required=True)
    ap.add_argument('--model-id', default='Qwen/Qwen2.5-VL-3B-Instruct')
    ap.add_argument('--retriever-id', default='google/siglip2-base-patch16-384')
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--no-4bit', action='store_true')
    args = ap.parse_args()
    run_mode(args.manifest, args.evidence, args.mode, args.output, args.model_id, args.retriever_id, args.top_k, not args.no_4bit)

if __name__ == '__main__':
    main()
