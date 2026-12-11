#!/usr/bin/env python3
"""
Compute-Efficient Adaptive Cross-Source Knowledge Reconciliation for Multimodal RAG.

Student-scale research implementation inspired by CoRe-MMRAG.

IMPORTANT
---------
This is NOT an exact reproduction of the ACL 2025 CoRe-MMRAG paper.
It is a resource-constrained research implementation for Google Colab/Kaggle.

Main pipeline
-------------
1. Parametric answer with Qwen2.5-VL-3B.
2. Image retrieval with SigLIP2 + FAISS.
3. Text+image evidence scoring over the retrieved top-k candidates.
4. External answer using the selected visual-text evidence.
5. Adaptive evidence gate:
   - keep internal answer when retrieval is weak and internal confidence is high;
   - use external answer when evidence and external confidence are strong;
   - otherwise invoke an explicit reconciliation call.

Expected evidence JSONL schema
-------------------------------
{
  "id": "unique-id",
  "title": "Wikipedia title",
  "text": "Wikipedia article/section text",
  "image_path": "/path/to/image.jpg",
  "wikipedia_url": "https://en.wikipedia.org/wiki/..."
}

Expected evaluation CSV schema
------------------------------
question,answer,image_path,wikipedia_url

Optional columns: id, wikipedia_title, question_type.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoModel, AutoProcessor
from transformers import BitsAndBytesConfig
from transformers import Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------


def choose_compute_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    try:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


def model_input_device(model: torch.nn.Module) -> torch.device:
    """Return the device of the first model parameter for single/multi-device setups."""
    return next(model.parameters()).device


def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalized_answer(text: str) -> str:
    text = clean_text(text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def answer_tokens(text: str) -> List[str]:
    return normalized_answer(text).split()


def token_f1(pred: str, gold: str) -> float:
    p = answer_tokens(pred)
    g = answer_tokens(gold)
    if not p or not g:
        return float(p == g)
    pc: Dict[str, int] = {}
    gc: Dict[str, int] = {}
    for tok in p:
        pc[tok] = pc.get(tok, 0) + 1
    for tok in g:
        gc[tok] = gc.get(tok, 0) + 1
    overlap = sum(min(c, gc.get(tok, 0)) for tok, c in pc.items())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2.0 * precision * recall / (precision + recall)


def split_gold_answers(text: str) -> List[str]:
    """Support E-VQA's pipe-separated multi-annotator answers."""
    raw = str(text)
    if "&&" in raw:
        # For multi-answer questions we keep the full answer string but also
        # permit exact matches to individual alternatives below.
        raw = raw.replace("&&", "|")
    answers = [x.strip() for x in raw.split("|") if x.strip()]
    return answers or [""]


def exact_match_any(pred: str, gold: str) -> float:
    p = normalized_answer(pred)
    return float(any(p == normalized_answer(g) for g in split_gold_answers(gold)))


def best_f1(pred: str, gold: str) -> float:
    return max(token_f1(pred, g) for g in split_gold_answers(gold))


def same_answer(a: str, b: str) -> bool:
    return normalized_answer(a) == normalized_answer(b)


def clamp01(x: Any, default: float = 0.5) -> float:
    try:
        v = float(x)
    except Exception:
        return default
    return max(0.0, min(1.0, v))


def normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


def minmax(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.full_like(arr, 0.5)
    return (arr - lo) / (hi - lo)


def load_rgb(path: str, max_dim: int = 768) -> Image.Image:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    image = Image.open(p).convert("RGB")
    if max(image.size) > max_dim:
        image.thumbnail((max_dim, max_dim))
    return image


def parse_jsonish(text: str) -> Dict[str, Any]:
    """Tolerant parser for JSON responses from small VLMs."""
    raw = str(text).strip()
    candidates = [raw]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.I | re.S)
    if fenced:
        candidates.append(fenced.group(1))
    brace = re.search(r"\{.*\}", raw, flags=re.S)
    if brace:
        candidates.append(brace.group(0))

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue

    first_line = raw.splitlines()[0].strip() if raw else ""
    return {"answer": first_line, "confidence": 0.5}


def safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


# -----------------------------------------------------------------------------
# Research records
# -----------------------------------------------------------------------------

@dataclass
class Evidence:
    id: str
    title: str
    text: str
    image_path: str
    wikipedia_url: str = ""


@dataclass
class RetrievalHit:
    evidence_id: str
    title: str
    wikipedia_url: str
    image_score: float
    text_score: float
    joint_score: float
    image_rank: int
    candidate_rank: int


@dataclass
class Prediction:
    row_id: str
    question: str
    gold_answer: str
    gold_url: str
    internal_answer: str
    internal_confidence: float
    external_answer: str
    external_confidence: float
    final_answer: str
    selected_id: str
    selected_title: str
    selected_url: str
    initial_topk_urls: str
    initial_topk_ids: str
    retrieval_score: float
    retrieval_margin: float
    route: str
    used_reconciliation: bool
    model_calls: int
    latency_sec: float


# -----------------------------------------------------------------------------
# Evidence I/O
# -----------------------------------------------------------------------------


def load_evidence_jsonl(path: str) -> List[Evidence]:
    entries: List[Evidence] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                image_path = str(obj.get("image_path", ""))
                if not image_path:
                    continue
                entries.append(
                    Evidence(
                        id=str(obj.get("id") or obj.get("wikipedia_url") or obj.get("title") or line_no),
                        title=str(obj.get("title", "")),
                        text=str(obj.get("text", "")),
                        image_path=image_path,
                        wikipedia_url=str(obj.get("wikipedia_url", "")),
                    )
                )
            except Exception as exc:
                print(f"[WARN] malformed evidence line {line_no}: {exc}")
    if not entries:
        raise RuntimeError(f"No usable evidence entries found in {path}")
    return entries


def save_jsonl(records: Iterable[Dict[str, Any]], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -----------------------------------------------------------------------------
# SigLIP2 retrieval
# -----------------------------------------------------------------------------

class SigLIP2Retriever:
    """Image-first retrieval followed by text+image joint scoring."""

    def __init__(
        self,
        model_id: str = "google/siglip2-base-patch16-224",
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_id)
        self.model.eval()
        if self.device_name == "cuda":
            self.model = self.model.to("cuda")
        self.processor = AutoProcessor.from_pretrained(model_id)

        self.entries: List[Evidence] = []
        self.image_embeddings_matrix: Optional[np.ndarray] = None
        self.text_embeddings_matrix: Optional[np.ndarray] = None
        self.index: Optional[faiss.Index] = None

    @property
    def device(self) -> torch.device:
        return model_input_device(self.model)

    @torch.inference_mode()
    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 16) -> np.ndarray:
        outputs: List[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = list(images[start:start + batch_size])
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            feats = self.model.get_image_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            feats = feats.float().detach().cpu().numpy()
            outputs.append(feats)
        if not outputs:
            raise ValueError("No images passed to encode_images")
        return normalize_rows(np.concatenate(outputs, axis=0))

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        outputs: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            inputs = self.processor(
                text=batch,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            feats = self.model.get_text_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            feats = feats.float().detach().cpu().numpy()
            outputs.append(feats)
        if not outputs:
            raise ValueError("No texts passed to encode_texts")
        return normalize_rows(np.concatenate(outputs, axis=0))

    def build_index(
        self,
        entries: Sequence[Evidence],
        image_batch_size: int = 16,
        text_batch_size: int = 32,
        skip_missing_images: bool = True,
    ) -> None:
        valid_entries: List[Evidence] = []
        images: List[Image.Image] = []
        for e in tqdm(entries, desc="Loading evidence images"):
            try:
                images.append(load_rgb(e.image_path))
                valid_entries.append(e)
            except Exception as exc:
                if skip_missing_images:
                    print(f"[WARN] skipping {e.id}: {exc}")
                else:
                    raise

        if not images:
            raise RuntimeError("No evidence images could be loaded.")

        image_emb = self.encode_images(images, batch_size=image_batch_size)
        text_strings = [f"{e.title}. {e.text[:1600]}" for e in valid_entries]
        text_emb = self.encode_texts(text_strings, batch_size=text_batch_size)

        index = faiss.IndexFlatIP(image_emb.shape[1])
        index.add(image_emb.astype(np.float32))

        self.entries = valid_entries
        self.image_embeddings_matrix = image_emb
        self.text_embeddings_matrix = text_emb
        self.index = index

    def save(self, out_dir: str) -> None:
        if self.index is None or self.image_embeddings_matrix is None or self.text_embeddings_matrix is None:
            raise RuntimeError("Build the index before saving.")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out / "image.index"))
        np.save(out / "image_embeddings.npy", self.image_embeddings_matrix)
        np.save(out / "text_embeddings.npy", self.text_embeddings_matrix)
        with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        with open(out / "config.json", "w", encoding="utf-8") as f:
            json.dump({"model_id": self.model_id}, f, indent=2)

    def load(self, index_dir: str) -> None:
        path = Path(index_dir)
        self.index = faiss.read_index(str(path / "image.index"))
        self.image_embeddings_matrix = np.load(path / "image_embeddings.npy")
        self.text_embeddings_matrix = np.load(path / "text_embeddings.npy")
        self.entries = []
        with open(path / "metadata.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                self.entries.append(Evidence(**obj))

    def search_image(self, query_image: Image.Image, k: int = 5) -> List[Tuple[Evidence, float, int]]:
        if self.index is None:
            raise RuntimeError("Retriever index is not built/loaded.")
        q = self.encode_images([query_image], batch_size=1)
        scores, ids = self.index.search(q.astype(np.float32), min(k, len(self.entries)))
        hits: List[Tuple[Evidence, float, int]] = []
        for score, idx in zip(scores[0], ids[0]):
            idx = int(idx)
            if idx < 0:
                continue
            hits.append((self.entries[idx], float(score), idx))
        return hits

    def score_candidates(
        self,
        query_image: Image.Image,
        question: str,
        candidates: Sequence[Tuple[Evidence, float, int]],
        image_weight: float = 0.60,
        text_weight: float = 0.40,
    ) -> List[RetrievalHit]:
        if self.image_embeddings_matrix is None or self.text_embeddings_matrix is None:
            raise RuntimeError("Embeddings are not available.")
        if not candidates:
            return []

        q_img = self.encode_images([query_image], batch_size=1)[0]
        q_txt = self.encode_texts([question], batch_size=1)[0]

        raw_image: List[float] = []
        raw_text: List[float] = []
        meta: List[Tuple[Evidence, int]] = []
        for entry, _initial_score, idx in candidates:
            raw_image.append(float(np.dot(q_img, self.image_embeddings_matrix[idx])))
            raw_text.append(float(np.dot(q_txt, self.text_embeddings_matrix[idx])))
            meta.append((entry, idx))

        image_norm = minmax(raw_image)
        text_norm = minmax(raw_text)

        hits: List[RetrievalHit] = []
        for rank, ((entry, idx), iscore, tscore) in enumerate(zip(meta, raw_image, raw_text), 1):
            joint = image_weight * float(image_norm[rank - 1]) + text_weight * float(text_norm[rank - 1])
            hits.append(
                RetrievalHit(
                    evidence_id=entry.id,
                    title=entry.title,
                    wikipedia_url=entry.wikipedia_url,
                    image_score=iscore,
                    text_score=tscore,
                    joint_score=joint,
                    image_rank=rank,
                    candidate_rank=rank,
                )
            )
        hits.sort(key=lambda x: x.joint_score, reverse=True)
        return hits


# -----------------------------------------------------------------------------
# Qwen2.5-VL-3B wrapper
# -----------------------------------------------------------------------------

class Qwen25VL:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        load_in_4bit: bool = True,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 768 * 28 * 28,
    ) -> None:
        dtype = choose_compute_dtype()
        kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "torch_dtype": "auto",
        }
        if load_in_4bit and torch.cuda.is_available():
            compute_dtype = dtype if dtype != torch.float32 else torch.float16
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

    @property
    def device(self) -> torch.device:
        return model_input_device(self.model)

    def generate(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int = 96,
    ) -> str:
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        generated_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs["input_ids"], outputs)
        ]
        return self.processor.batch_decode(
            generated_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    def _json_answer(self, raw: str) -> Dict[str, Any]:
        obj = parse_jsonish(raw)
        return {
            "answer": str(obj.get("answer", "")).strip(),
            "confidence": clamp01(obj.get("confidence", 0.5)),
        }

    def internal_answer(self, question: str, query_image: Image.Image) -> Dict[str, Any]:
        prompt = (
            "Answer the question using only your internal knowledge. "
            "Return JSON only in the form {\"answer\": \"...\", \"confidence\": 0.0}. "
            "Confidence must be a number from 0 to 1. Keep the answer under 10 words.\n"
            f"Question: {question}"
        )
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": query_image},
                {"type": "text", "text": prompt},
            ],
        }]
        return self._json_answer(self.generate(messages))

    def external_answer(
        self,
        question: str,
        query_image: Image.Image,
        evidence: Evidence,
    ) -> Dict[str, Any]:
        evidence_image = load_rgb(evidence.image_path)
        prompt = (
            "Answer the question using the retrieved visual and textual evidence. "
            "Do not invent facts that are contradicted by the evidence. "
            "Return JSON only in the form {\"answer\": \"...\", \"confidence\": 0.0}. "
            "Confidence must be a number from 0 to 1. Keep the answer under 10 words.\n"
            f"Question: {question}\n"
            f"Wikipedia title: {evidence.title}\n"
            f"Wikipedia evidence: {evidence.text[:6000]}"
        )
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": query_image},
                {"type": "image", "image": evidence_image},
                {"type": "text", "text": prompt},
            ],
        }]
        return self._json_answer(self.generate(messages))

    def reconcile(
        self,
        question: str,
        query_image: Image.Image,
        evidence: Evidence,
        internal: Dict[str, Any],
        external: Dict[str, Any],
    ) -> Dict[str, Any]:
        evidence_image = load_rgb(evidence.image_path)
        prompt = (
            "Reconcile the two candidate answers. Use the query image, retrieved image, and Wikipedia text. "
            "Prefer a source only when it is better supported by the evidence. "
            "Return JSON only in the form {\"answer\": \"...\", \"confidence\": 0.0}. "
            "Keep the answer under 10 words.\n"
            f"Question: {question}\n"
            f"Internal answer: {internal['answer']} (confidence={internal['confidence']:.2f})\n"
            f"External answer: {external['answer']} (confidence={external['confidence']:.2f})\n"
            f"Wikipedia title: {evidence.title}\n"
            f"Wikipedia evidence: {evidence.text[:6000]}"
        )
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": query_image},
                {"type": "image", "image": evidence_image},
                {"type": "text", "text": prompt},
            ],
        }]
        return self._json_answer(self.generate(messages))


# -----------------------------------------------------------------------------
# Adaptive research method
# -----------------------------------------------------------------------------

@dataclass
class GateConfig:
    retrieval_threshold: float = 0.58
    internal_high_confidence: float = 0.78
    external_confidence_margin: float = 0.10
    reconcile_confidence_gap: float = 0.08
    image_weight: float = 0.60
    text_weight: float = 0.40


class AdaptiveCoRe:
    def __init__(self, model: Qwen25VL, retriever: SigLIP2Retriever, config: GateConfig, top_k: int = 5):
        self.model = model
        self.retriever = retriever
        self.config = config
        self.top_k = top_k

    def _make_prediction(
        self,
        row_id: str,
        question: str,
        gold_answer: str,
        gold_url: str,
        internal: Dict[str, Any],
        external: Dict[str, Any],
        final_answer: str,
        selected: Evidence,
        selected_url: str,
        topk_urls: List[str],
        topk_ids: List[str],
        retrieval_score: float,
        retrieval_margin: float,
        route: str,
        used_reconciliation: bool,
        model_calls: int,
        latency_sec: float,
    ) -> Prediction:
        return Prediction(
            row_id=row_id,
            question=question,
            gold_answer=gold_answer,
            gold_url=gold_url,
            internal_answer=internal["answer"],
            internal_confidence=float(internal["confidence"]),
            external_answer=external.get("answer", "") if external else "",
            external_confidence=float(external.get("confidence", 0.0)) if external else 0.0,
            final_answer=final_answer,
            selected_id=selected.id,
            selected_title=selected.title,
            selected_url=selected_url,
            initial_topk_urls="|".join(topk_urls),
            initial_topk_ids="|".join(topk_ids),
            retrieval_score=float(retrieval_score),
            retrieval_margin=float(retrieval_margin),
            route=route,
            used_reconciliation=used_reconciliation,
            model_calls=model_calls,
            latency_sec=float(latency_sec),
        )

    def predict(self, row: pd.Series) -> Prediction:
        start = time.perf_counter()
        row_id = str(row.get("id", ""))
        question = str(row["question"])
        gold_answer = str(row.get("answer", ""))
        gold_url = str(row.get("wikipedia_url", ""))
        query_image = load_rgb(str(row["image_path"]))

        internal = self.model.internal_answer(question, query_image)
        model_calls = 1

        candidates = self.retriever.search_image(query_image, self.top_k)
        candidate_entries = [x[0] for x in candidates]
        topk_urls = [x[0].wikipedia_url for x in candidates]
        topk_ids = [x[0].id for x in candidates]

        ranked = self.retriever.score_candidates(
            query_image,
            question,
            candidates,
            image_weight=self.config.image_weight,
            text_weight=self.config.text_weight,
        )
        if not ranked:
            raise RuntimeError("No retrieval candidates found.")

        selected_hit = ranked[0]
        selected = next(e for e in candidate_entries if e.id == selected_hit.evidence_id)
        second_score = ranked[1].joint_score if len(ranked) > 1 else selected_hit.joint_score
        retrieval_margin = selected_hit.joint_score - second_score

        # Gate 1: high internal confidence + weak retrieved evidence.
        if (
            selected_hit.joint_score < self.config.retrieval_threshold
            and internal["confidence"] >= self.config.internal_high_confidence
        ):
            return self._make_prediction(
                row_id, question, gold_answer, gold_url, internal, {}, internal["answer"],
                selected, selected.wikipedia_url, topk_urls, topk_ids,
                selected_hit.joint_score, retrieval_margin,
                "keep_internal_weak_retrieval", False, model_calls,
                time.perf_counter() - start,
            )

        external = self.model.external_answer(question, query_image, selected)
        model_calls += 1

        # Gate 2: identical answers need no third call.
        if same_answer(internal["answer"], external["answer"]):
            return self._make_prediction(
                row_id, question, gold_answer, gold_url, internal, external, internal["answer"],
                selected, selected.wikipedia_url, topk_urls, topk_ids,
                selected_hit.joint_score, retrieval_margin,
                "agree", False, model_calls, time.perf_counter() - start,
            )

        # Gate 3: strong evidence + clearly stronger external confidence.
        if (
            selected_hit.joint_score >= self.config.retrieval_threshold
            and external["confidence"] >= internal["confidence"] + self.config.external_confidence_margin
        ):
            return self._make_prediction(
                row_id, question, gold_answer, gold_url, internal, external, external["answer"],
                selected, selected.wikipedia_url, topk_urls, topk_ids,
                selected_hit.joint_score, retrieval_margin,
                "use_external", False, model_calls, time.perf_counter() - start,
            )

        # Gate 4: clearly stronger internal confidence and/or weak retrieval.
        if (
            internal["confidence"] >= external["confidence"] + self.config.reconcile_confidence_gap
            or selected_hit.joint_score < self.config.retrieval_threshold
        ):
            return self._make_prediction(
                row_id, question, gold_answer, gold_url, internal, external, internal["answer"],
                selected, selected.wikipedia_url, topk_urls, topk_ids,
                selected_hit.joint_score, retrieval_margin,
                "keep_internal", False, model_calls, time.perf_counter() - start,
            )

        # Gate 5: genuine conflict -> expensive reconciliation.
        reconciled = self.model.reconcile(question, query_image, selected, internal, external)
        model_calls += 1
        return self._make_prediction(
            row_id, question, gold_answer, gold_url, internal, external, reconciled["answer"],
            selected, selected.wikipedia_url, topk_urls, topk_ids,
            selected_hit.joint_score, retrieval_margin,
            "reconcile", True, model_calls, time.perf_counter() - start,
        )


# -----------------------------------------------------------------------------
# Baselines
# -----------------------------------------------------------------------------

class BaselineRunner:
    def __init__(self, model: Qwen25VL, retriever: Optional[SigLIP2Retriever], top_k: int = 5, config: Optional[GateConfig] = None):
        self.model = model
        self.retriever = retriever
        self.top_k = top_k
        self.config = config or GateConfig()

    def run_row(self, row: pd.Series, mode: str) -> Prediction:
        start = time.perf_counter()
        row_id = str(row.get("id", ""))
        question = str(row["question"])
        gold_answer = str(row.get("answer", ""))
        gold_url = str(row.get("wikipedia_url", ""))
        image = load_rgb(str(row["image_path"]))

        internal = self.model.internal_answer(question, image)
        calls = 1
        empty_external: Dict[str, Any] = {}

        if mode == "parametric":
            return Prediction(
                row_id=row_id, question=question, gold_answer=gold_answer, gold_url=gold_url,
                internal_answer=internal["answer"], internal_confidence=internal["confidence"],
                external_answer="", external_confidence=0.0, final_answer=internal["answer"],
                selected_id="", selected_title="", selected_url="", initial_topk_urls="", initial_topk_ids="",
                retrieval_score=0.0, retrieval_margin=0.0, route="parametric", used_reconciliation=False,
                model_calls=calls, latency_sec=time.perf_counter() - start,
            )

        if self.retriever is None:
            raise RuntimeError("Retriever is required for non-parametric modes.")

        candidates = self.retriever.search_image(image, self.top_k)
        ranked = self.retriever.score_candidates(
            image, question, candidates,
            image_weight=self.config.image_weight,
            text_weight=self.config.text_weight,
        )
        selected_hit = ranked[0]
        selected = next(e for e in self.retriever.entries if e.id == selected_hit.evidence_id)
        second = ranked[1].joint_score if len(ranked) > 1 else selected_hit.joint_score
        margin = selected_hit.joint_score - second
        top_urls = [x[0].wikipedia_url for x in candidates]
        top_ids = [x[0].id for x in candidates]

        external = self.model.external_answer(question, image, selected)
        calls += 1

        if mode == "always_retrieve":
            final = external["answer"]
            route = "always_retrieve"
            rec = False
        elif mode == "core_lite":
            if same_answer(internal["answer"], external["answer"]):
                final = internal["answer"]
                route = "agree"
                rec = False
            else:
                final_obj = self.model.reconcile(question, image, selected, internal, external)
                final = final_obj["answer"]
                calls += 1
                route = "reconcile"
                rec = True
        else:
            raise ValueError(f"Unknown baseline mode: {mode}")

        return Prediction(
            row_id=row_id, question=question, gold_answer=gold_answer, gold_url=gold_url,
            internal_answer=internal["answer"], internal_confidence=internal["confidence"],
            external_answer=external.get("answer", ""), external_confidence=external.get("confidence", 0.0),
            final_answer=final, selected_id=selected.id, selected_title=selected.title,
            selected_url=selected.wikipedia_url, initial_topk_urls="|".join(top_urls),
            initial_topk_ids="|".join(top_ids), retrieval_score=selected_hit.joint_score,
            retrieval_margin=margin, route=route, used_reconciliation=rec,
            model_calls=calls, latency_sec=time.perf_counter() - start,
        )


def predictions_to_frame(predictions: Sequence[Prediction]) -> pd.DataFrame:
    return pd.DataFrame([asdict(p) for p in predictions])


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------


def retrieval_recall(df: pd.DataFrame, k: int) -> float:
    if df.empty or "gold_url" not in df.columns or "initial_topk_urls" not in df.columns:
        return float("nan")
    hits = []
    for _, row in df.iterrows():
        golds = set([x for x in str(row["gold_url"]).split("|") if x])
        topk = [x for x in str(row["initial_topk_urls"]).split("|") if x][:k]
        hits.append(float(bool(golds.intersection(topk))))
    return float(np.mean(hits)) if hits else float("nan")


def evaluate_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"n": 0}
    out: Dict[str, Any] = {"n": int(len(df))}
    em = [exact_match_any(r["final_answer"], r["gold_answer"]) for _, r in df.iterrows()]
    f1 = [best_f1(r["final_answer"], r["gold_answer"]) for _, r in df.iterrows()]
    out["exact_match"] = float(np.mean(em))
    out["token_f1"] = float(np.mean(f1))
    out["recall@1"] = retrieval_recall(df, 1)
    out["recall@5"] = retrieval_recall(df, 5)
    out["avg_latency_sec"] = float(df["latency_sec"].mean())
    out["avg_model_calls"] = float(df["model_calls"].mean())
    out["reconciliation_rate"] = float(df["used_reconciliation"].astype(float).mean())
    out["external_route_rate"] = float((df["route"].astype(str) == "use_external").mean())
    out["internal_route_rate"] = float(df["route"].astype(str).str.startswith("keep_internal").mean())

    # A simple PRKI diagnostic: internal was correct but final answer became incorrect.
    internal_correct = [exact_match_any(r["internal_answer"], r["gold_answer"]) for _, r in df.iterrows()]
    final_correct = [exact_match_any(r["final_answer"], r["gold_answer"]) for _, r in df.iterrows()]
    prki_bad = [float(i == 1.0 and f == 0.0) for i, f in zip(internal_correct, final_correct)]
    out["internal_to_final_regression"] = float(np.mean(prki_bad))

    # Error recovery: internal wrong but final correct.
    recovered = [float(i == 0.0 and f == 1.0) for i, f in zip(internal_correct, final_correct)]
    out["retrieval_recovery_rate"] = float(np.mean(recovered))
    return out


def save_prediction_csv(predictions: Sequence[Prediction], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    predictions_to_frame(predictions).to_csv(path, index=False)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def build_retriever(args: argparse.Namespace, entries: Optional[List[Evidence]] = None) -> SigLIP2Retriever:
    retriever = SigLIP2Retriever(model_id=args.retriever_id)
    if args.index_dir:
        retriever.load(args.index_dir)
    else:
        if entries is None:
            raise ValueError("Evidence entries are required when --index-dir is not supplied.")
        retriever.build_index(
            entries,
            image_batch_size=args.image_batch_size,
            text_batch_size=args.text_batch_size,
            skip_missing_images=True,
        )
        if args.save_index_dir:
            retriever.save(args.save_index_dir)
    return retriever


def run_experiment(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.manifest).fillna("")
    required = {"question", "answer", "image_path"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    if args.limit:
        df = df.iloc[: args.limit].copy()

    entries = load_evidence_jsonl(args.evidence) if args.evidence else None

    model = Qwen25VL(
        model_id=args.model_id,
        load_in_4bit=not args.no_4bit,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    retriever = None
    if args.mode != "parametric":
        retriever = build_retriever(args, entries)

    predictions: List[Prediction] = []
    config = GateConfig(
        retrieval_threshold=args.retrieval_threshold,
        internal_high_confidence=args.internal_high_confidence,
        external_confidence_margin=args.external_confidence_margin,
        reconcile_confidence_gap=args.reconcile_confidence_gap,
        image_weight=args.image_weight,
        text_weight=args.text_weight,
    )

    if args.mode == "adaptive":
        pipeline = AdaptiveCoRe(model, retriever, config, top_k=args.top_k)  # type: ignore[arg-type]
        iterator = df.iterrows()
        for _, row in tqdm(iterator, total=len(df), desc="Adaptive CoRe"):
            try:
                predictions.append(pipeline.predict(row))
            except Exception as exc:
                print(f"[ERROR] {row.get('id', '')}: {exc}")
    else:
        runner = BaselineRunner(model, retriever, top_k=args.top_k, config=config)
        iterator = df.iterrows()
        for _, row in tqdm(iterator, total=len(df), desc=args.mode):
            try:
                predictions.append(runner.run_row(row, args.mode))
            except Exception as exc:
                print(f"[ERROR] {row.get('id', '')}: {exc}")

    save_prediction_csv(predictions, args.output)
    metrics = evaluate_dataframe(predictions_to_frame(predictions))
    print(json.dumps(metrics, indent=2))
    metrics_path = Path(args.output).with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Student-scale Adaptive CoRe-MMRAG")
    p.add_argument("--manifest", required=True, help="Evaluation CSV with question, answer, image_path")
    p.add_argument("--evidence", default="", help="Evidence JSONL")
    p.add_argument("--output", required=True, help="Output prediction CSV")
    p.add_argument("--mode", choices=["parametric", "always_retrieve", "core_lite", "adaptive"], default="adaptive")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--retriever-id", default="google/siglip2-base-patch16-224")
    p.add_argument("--index-dir", default="", help="Load an existing FAISS/embedding index")
    p.add_argument("--save-index-dir", default="", help="Save newly built index here")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--image-batch-size", type=int, default=16)
    p.add_argument("--text-batch-size", type=int, default=32)
    p.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    p.add_argument("--max-pixels", type=int, default=768 * 28 * 28)
    p.add_argument("--retrieval-threshold", type=float, default=0.58)
    p.add_argument("--internal-high-confidence", type=float, default=0.78)
    p.add_argument("--external-confidence-margin", type=float, default=0.10)
    p.add_argument("--reconcile-confidence-gap", type=float, default=0.08)
    p.add_argument("--image-weight", type=float, default=0.60)
    p.add_argument("--text-weight", type=float, default=0.40)
    return p


def main() -> None:
    args = make_parser().parse_args()
    if args.mode != "parametric" and not args.evidence and not args.index_dir:
        raise SystemExit("--evidence is required unless --index-dir is provided")
    run_experiment(args)


if __name__ == "__main__":
    main()
