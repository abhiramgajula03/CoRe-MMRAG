#!/usr/bin/env python3
"""
Student-scale Adaptive CoRe-MMRAG

A compute-efficient research implementation inspired by CoRe-MMRAG.
It is NOT an exact reproduction of the ACL 2025 paper.

Pipeline
--------
1. Parametric answer with Qwen2.5-VL-3B (optionally 4-bit).
2. Image retrieval with SigLIP2 + FAISS.
3. Joint evidence score from image/text embeddings.
4. External answer from the top evidence item.
5. Adaptive gate:
   - keep internal answer when retrieval is weak and internal confidence is high;
   - use external answer when evidence is strong and external confidence wins;
   - call a final reconciliation prompt only for close conflicts.

Input knowledge file (JSONL)
-----------------------------
Each line must be a JSON object with:
{
  "id": "unique-id",
  "title": "Wikipedia title",
  "text": "evidence text",
  "image_path": "/absolute/or/relative/path/to/image.jpg",
  "wikipedia_url": "https://en.wikipedia.org/wiki/..."
}

Evaluation manifest CSV
-----------------------
Columns:
  question, answer, image_path, wikipedia_url
Optional:
  id, wikipedia_title
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


def choose_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    try:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text


def answer_tokens(text: str) -> List[str]:
    return clean_text(text).split()


def token_f1(pred: str, gold: str) -> float:
    p = answer_tokens(pred)
    g = answer_tokens(gold)
    if not p or not g:
        return float(p == g)
    p_counts: Dict[str, int] = {}
    g_counts: Dict[str, int] = {}
    for x in p:
        p_counts[x] = p_counts.get(x, 0) + 1
    for x in g:
        g_counts[x] = g_counts.get(x, 0) + 1
    overlap = sum(min(c, g_counts.get(tok, 0)) for tok, c in p_counts.items())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def parse_jsonish(text: str) -> Dict[str, Any]:
    """Parse model JSON, with a tolerant fallback."""
    text = text.strip()
    candidates = [text]
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    # Fallback: use first line as the answer and a middle confidence.
    answer = text.splitlines()[0].strip() if text else ""
    return {"answer": answer, "confidence": 0.5}


def clamp01(value: Any, default: float = 0.5) -> float:
    try:
        x = float(value)
    except Exception:
        return default
    return max(0.0, min(1.0, x))


def same_answer(a: str, b: str) -> bool:
    return clean_text(a) == clean_text(b)


def load_rgb(path: str, max_dim: int = 768) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim))
    return img


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


def minmax(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    if abs(hi - lo) < 1e-8:
        return np.full_like(arr, 0.5)
    return (arr - lo) / (hi - lo)


# -----------------------------------------------------------------------------
# Data structures
# -----------------------------------------------------------------------------

@dataclass
class Evidence:
    id: str
    title: str
    text: str
    image_path: str
    wikipedia_url: str = ""


@dataclass
class QAResult:
    row_id: str
    question: str
    gold_answer: str
    internal_answer: str
    external_answer: str
    final_answer: str
    internal_confidence: float
    external_confidence: float
    retrieval_score: float
    retrieval_margin: float
    route: str
    selected_id: str
    selected_title: str
    used_reconciliation: bool
    model_calls: int
    latency_sec: float


# -----------------------------------------------------------------------------
# SigLIP2 retrieval
# -----------------------------------------------------------------------------

class SigLIPRetriever:
    def __init__(
        self,
        model_id: str = "google/siglip2-base-patch16-384",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_id, device_map="auto" if self.device == "cuda" else None)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.index: faiss.Index | None = None
        self.entries: List[Evidence] = []
        self.text_embeddings: np.ndarray | None = None

    @torch.no_grad()
    def image_embeddings(self, images: Sequence[Image.Image], batch_size: int = 8) -> np.ndarray:
        all_features: List[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = list(images[start:start + batch_size])
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.model.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            feats = self.model.get_image_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            feats = feats.detach().float().cpu().numpy()
            all_features.append(feats)
        return normalize_rows(np.concatenate(all_features, axis=0).astype(np.float32))

    @torch.no_grad()
    def text_embeddings(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        all_features: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            inputs = self.processor(text=batch, padding=True, truncation=True, return_tensors="pt")
            inputs = {k: v.to(self.model.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            feats = self.model.get_text_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            feats = feats.detach().float().cpu().numpy()
            all_features.append(feats)
        return normalize_rows(np.concatenate(all_features, axis=0).astype(np.float32))

    def build_index(self, entries: Sequence[Evidence], batch_size: int = 8) -> None:
        entries = list(entries)
        valid_entries: List[Evidence] = []
        images: List[Image.Image] = []
        for e in entries:
            try:
                images.append(load_rgb(e.image_path))
                valid_entries.append(e)
            except Exception as exc:
                print(f"[WARN] image skipped: {e.image_path} -> {exc}")
        if not images:
            raise RuntimeError("No usable evidence images were found.")
        image_emb = self.image_embeddings(images, batch_size=batch_size)
        self.text_embeddings_cache = self.text_embeddings(
            [f"{e.title}. {e.text[:1200]}" for e in valid_entries], batch_size=batch_size
        )
        self.entries = valid_entries
        self.index = faiss.IndexFlatIP(image_emb.shape[1])
        self.index.add(image_emb.astype(np.float32))
        self._image_embeddings = image_emb

    def search(self, query_image: Image.Image, k: int = 5) -> List[Tuple[Evidence, float, int]]:
        if self.index is None:
            raise RuntimeError("Index has not been built.")
        q = self.image_embeddings([query_image], batch_size=1)
        scores, ids = self.index.search(q, min(k, len(self.entries)))
        return [
            (self.entries[idx], float(score), int(idx))
            for score, idx in zip(scores[0], ids[0])
            if idx >= 0
        ]

    def joint_scores(
        self,
        query_image: Image.Image,
        query_text: str,
        candidates: Sequence[Tuple[Evidence, float, int]],
        image_weight: float = 0.6,
        text_weight: float = 0.4,
    ) -> List[Tuple[Evidence, float, float, float, int]]:
        q_img = self.image_embeddings([query_image], batch_size=1)[0]
        q_txt = self.text_embeddings([query_text], batch_size=1)[0]
        raw: List[Tuple[Evidence, float, float, int]] = []
        for e, _retrieval_score, idx in candidates:
            image_score = float(np.dot(q_img, self._image_embeddings[idx]))
            text_score = float(np.dot(q_txt, self.text_embeddings_cache[idx]))
            raw.append((e, image_score, text_score, idx))
        image_vals = minmax([r[1] for r in raw])
        text_vals = minmax([r[2] for r in raw])
        results: List[Tuple[Evidence, float, float, float, int]] = []
        for j, (e, image_score, text_score, idx) in enumerate(raw):
            joint = image_weight * float(image_vals[j]) + text_weight * float(text_vals[j])
            results.append((e, joint, image_score, text_score, idx))
        results.sort(key=lambda x: x[1], reverse=True)
        return results


# -----------------------------------------------------------------------------
# Qwen2.5-VL
# -----------------------------------------------------------------------------

class QwenVL:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        load_in_4bit: bool = True,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 768 * 28 * 28,
    ) -> None:
        self.model_id = model_id
        self.dtype = choose_dtype()
        kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "torch_dtype": self.dtype,
        }
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.dtype if self.dtype != torch.float32 else torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

    def generate(self, messages: List[Dict[str, Any]], max_new_tokens: int = 128) -> str:
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        model_device = next(self.model.parameters()).device
        inputs = {k: v.to(model_device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], generated)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def answer_with_confidence(self, question: str, query_image: Image.Image) -> Dict[str, Any]:
        prompt = (
            "Answer the question using only your internal knowledge. "
            "Return JSON only with keys answer and confidence. "
            "confidence must be a number from 0 to 1. Keep answer under 10 words.\n"
            f"Question: {question}"
        )
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": query_image},
                {"type": "text", "text": prompt},
            ],
        }]
        raw = self.generate(messages)
        obj = parse_jsonish(raw)
        return {"answer": str(obj.get("answer", raw)).strip(), "confidence": clamp01(obj.get("confidence", 0.5))}

    def external_answer(
        self,
        question: str,
        query_image: Image.Image,
        evidence: Evidence,
    ) -> Dict[str, Any]:
        evidence_image = load_rgb(evidence.image_path)
        prompt = (
            "Use the retrieved multimodal evidence to answer the question. "
            "Return JSON only with keys answer and confidence. "
            "confidence must be a number from 0 to 1. Keep answer under 10 words.\n"
            f"Question: {question}\n"
            f"Wikipedia title: {evidence.title}\n"
            f"Wikipedia evidence: {evidence.text[:5000]}"
        )
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": query_image},
                {"type": "image", "image": evidence_image},
                {"type": "text", "text": prompt},
            ],
        }]
        raw = self.generate(messages)
        obj = parse_jsonish(raw)
        return {"answer": str(obj.get("answer", raw)).strip(), "confidence": clamp01(obj.get("confidence", 0.5))}

    def reconcile(
        self,
        question: str,
        query_image: Image.Image,
        evidence: Evidence,
        internal_answer: str,
        external_answer: str,
        internal_confidence: float,
        external_confidence: float,
    ) -> Dict[str, Any]:
        evidence_image = load_rgb(evidence.image_path)
        prompt = (
            "Reconcile two candidate answers using the image and retrieved evidence. "
            "Prefer the answer supported by stronger evidence. Return JSON only with keys answer and confidence. "
            "Keep answer under 10 words.\n"
            f"Question: {question}\n"
            f"Internal answer: {internal_answer} (confidence={internal_confidence:.2f})\n"
            f"External answer: {external_answer} (confidence={external_confidence:.2f})\n"
            f"Wikipedia title: {evidence.title}\n"
            f"Wikipedia evidence: {evidence.text[:5000]}"
        )
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": query_image},
                {"type": "image", "image": evidence_image},
                {"type": "text", "text": prompt},
            ],
        }]
        raw = self.generate(messages)
        obj = parse_jsonish(raw)
        return {"answer": str(obj.get("answer", raw)).strip(), "confidence": clamp01(obj.get("confidence", 0.5))}


# -----------------------------------------------------------------------------
# Adaptive CoRe pipeline
# -----------------------------------------------------------------------------

class AdaptiveCore:
    def __init__(
        self,
        qwen: QwenVL,
        retriever: SigLIPRetriever,
        top_k: int = 5,
        retrieval_threshold: float = 0.58,
        internal_high_confidence: float = 0.78,
        conflict_margin: float = 0.10,
        reconciliation_margin: float = 0.08,
    ) -> None:
        self.qwen = qwen
        self.retriever = retriever
        self.top_k = top_k
        self.retrieval_threshold = retrieval_threshold
        self.internal_high_confidence = internal_high_confidence
        self.conflict_margin = conflict_margin
        self.reconciliation_margin = reconciliation_margin

    def predict(self, row_id: str, image_path: str, question: str, gold_answer: str = "") -> QAResult:
        start = time.perf_counter()
        query_image = load_rgb(image_path)
        model_calls = 1

        internal = self.qwen.answer_with_confidence(question, query_image)
        candidates = self.retriever.search(query_image, k=self.top_k)
        joint = self.retriever.joint_scores(query_image, question, candidates)
        best = joint[0]
        best_entry, best_joint, _image_score, _text_score, _idx = best
        second_joint = joint[1][1] if len(joint) > 1 else best_joint
        margin = float(best_joint - second_joint)

        # First gate: if evidence is weak, do not make another multimodal call.
        if best_joint < self.retrieval_threshold and internal["confidence"] >= self.internal_high_confidence:
            latency = time.perf_counter() - start
            return QAResult(
                row_id=row_id,
                question=question,
                gold_answer=gold_answer,
                internal_answer=internal["answer"],
                external_answer="",
                final_answer=internal["answer"],
                internal_confidence=internal["confidence"],
                external_confidence=0.0,
                retrieval_score=best_joint,
                retrieval_margin=margin,
                route="keep_internal_weak_retrieval",
                selected_id=best_entry.id,
                selected_title=best_entry.title,
                used_reconciliation=False,
                model_calls=model_calls,
                latency_sec=latency,
            )

        external = self.qwen.external_answer(question, query_image, best_entry)
        model_calls += 1

        # Agreement: no extra reconciliation call needed.
        if same_answer(internal["answer"], external["answer"]):
            final_answer = internal["answer"]
            route = "agree_use_common_answer"
            used_reconciliation = False
        elif (
            best_joint >= self.retrieval_threshold
            and external["confidence"] >= internal["confidence"] + self.conflict_margin
        ):
            final_answer = external["answer"]
            route = "use_strong_external_evidence"
            used_reconciliation = False
        elif (
            internal["confidence"] >= external["confidence"] + self.conflict_margin
            or best_joint < self.retrieval_threshold
        ):
            final_answer = internal["answer"]
            route = "keep_internal_confidence"
            used_reconciliation = False
        else:
            rec = self.qwen.reconcile(
                question,
                query_image,
                best_entry,
                internal["answer"],
                external["answer"],
                internal["confidence"],
                external["confidence"],
            )
            model_calls += 1
            final_answer = rec["answer"]
            route = "reconcile_conflict"
            used_reconciliation = True

        latency = time.perf_counter() - start
        return QAResult(
            row_id=row_id,
            question=question,
            gold_answer=gold_answer,
            internal_answer=internal["answer"],
            external_answer=external["answer"],
            final_answer=final_answer,
            internal_confidence=internal["confidence"],
            external_confidence=external["confidence"],
            retrieval_score=best_joint,
            retrieval_margin=margin,
            route=route,
            selected_id=best_entry.id,
            selected_title=best_entry.title,
            used_reconciliation=used_reconciliation,
            model_calls=model_calls,
            latency_sec=latency,
        )


# -----------------------------------------------------------------------------
# I/O
# -----------------------------------------------------------------------------


def load_knowledge_jsonl(path: str) -> List[Evidence]:
    items: List[Evidence] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(Evidence(
                id=str(obj.get("id") or obj.get("wikipedia_url") or obj.get("title")),
                title=str(obj.get("title", "")),
                text=str(obj.get("text", "")),
                image_path=str(obj["image_path"]),
                wikipedia_url=str(obj.get("wikipedia_url", "")),
            ))
    return items


def run_manifest(
    manifest_csv: str,
    evidence_jsonl: str,
    output_csv: str,
    model_id: str,
    retriever_id: str,
    load_in_4bit: bool,
    top_k: int,
) -> pd.DataFrame:
    df = pd.read_csv(manifest_csv).fillna("")
    required = {"question", "answer", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    evidence = load_knowledge_jsonl(evidence_jsonl)
    retriever = SigLIPRetriever(retriever_id)
    retriever.build_index(evidence)
    qwen = QwenVL(model_id=model_id, load_in_4bit=load_in_4bit)
    pipeline = AdaptiveCore(qwen, retriever, top_k=top_k)

    results: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        row_id = str(row.get("id") or idx)
        try:
            result = pipeline.predict(
                row_id=row_id,
                image_path=str(row["image_path"]),
                question=str(row["question"]),
                gold_answer=str(row["answer"]),
            )
            results.append(asdict(result))
        except Exception as exc:
            print(f"[ERROR] row {row_id}: {exc}")
    out = pd.DataFrame(results)
    out.to_csv(output_csv, index=False)
    return out


def evaluate_predictions(path: str) -> Dict[str, float]:
    df = pd.read_csv(path).fillna("")
    if df.empty:
        return {"n": 0}
    exact = []
    f1s = []
    for _, row in df.iterrows():
        golds = [x.strip() for x in str(row["gold_answer"]).split("|") if x.strip()]
        pred = str(row["final_answer"])
        exact.append(float(any(clean_text(pred) == clean_text(g) for g in golds)))
        f1s.append(max(token_f1(pred, g) for g in golds) if golds else 0.0)
    summary = {
        "n": int(len(df)),
        "exact_match": float(np.mean(exact)),
        "token_f1": float(np.mean(f1s)),
        "avg_latency_sec": float(df["latency_sec"].mean()),
        "avg_model_calls": float(df["model_calls"].mean()),
        "reconciliation_rate": float(df["used_reconciliation"].mean()),
        "internal_route_rate": float(df["route"].str.contains("keep_internal").mean()),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Student-scale Adaptive CoRe-MMRAG")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run")
    run_p.add_argument("--manifest", required=True)
    run_p.add_argument("--evidence", required=True)
    run_p.add_argument("--output", default="results.csv")
    run_p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    run_p.add_argument("--retriever-id", default="google/siglip2-base-patch16-384")
    run_p.add_argument("--top-k", type=int, default=5)
    run_p.add_argument("--no-4bit", action="store_true")

    eval_p = sub.add_parser("evaluate")
    eval_p.add_argument("--predictions", required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        run_manifest(
            manifest_csv=args.manifest,
            evidence_jsonl=args.evidence,
            output_csv=args.output,
            model_id=args.model_id,
            retriever_id=args.retriever_id,
            load_in_4bit=not args.no_4bit,
            top_k=args.top_k,
        )
    else:
        print(json.dumps(evaluate_predictions(args.predictions), indent=2))


if __name__ == "__main__":
    main()
