# CoRe-MMRAG: Fast Cascade Gating and Rule-Based Arbitration for Multimodal RAG

CoRe-MMRAG is a resource-constrained research implementation of multimodal Retrieval-Augmented Generation (MM-RAG) for knowledge-intensive Visual Question Answering (VQA). It explores whether explicit evidence selection and deterministic source arbitration can reduce the errors caused by asking a vision-language model (VLM) to generatively reconcile conflicting internal knowledge and retrieved information.

> **Project note:** This repository contains the Kaggle worker notebook and the final result-merging/evaluation notebook. The experiment also depends on external Kaggle datasets and generated artifacts described below. This implementation is inspired by the CoRe-MMRAG research direction; it is **not an exact reproduction** of the original ACL 2025 paper.

## Problem

A vision-language model may produce an incorrect answer when a question requires fine-grained or domain-specific knowledge. Retrieval can provide relevant external evidence, but a generative model may still blend that evidence with its own incorrect parametric knowledge. This can lead to a *generative compromise* in which the final answer is less reliable than the retrieved evidence.

This project investigates a pipeline that separates:

1. **Retrieval** – find relevant visual and textual evidence.
2. **Extraction** – extract a short answer grounded in the selected article.
3. **Arbitration** – use explicit rules to decide whether to retain the model's internal answer or use the external answer.

## Proposed approach

The implementation uses two parallel information paths:

- **Parametric path:** Qwen2.5-VL produces an answer from the input image and question using its learned knowledge.
- **Retrieval path:** SigLIP2 and FAISS retrieve candidate evidence; a Fast Cascade score selects the leading candidate; the VLM extracts an answer and supporting evidence from that article.

The two paths are then passed to **Cascade-based Tri-state Sentiment Arbitration (CTSA)**.

### 1. Multimodal retrieval and Fast Cascade

- Encode the query image and evidence images using `google/siglip2-base-patch16-224`.
- Use FAISS with inner-product similarity to retrieve the Top-5 visual candidates.
- Re-score candidates using four relevance signals:
  - image-to-image similarity: **0.45**
  - question-to-title similarity: **0.25**
  - question-to-article-text similarity: **0.20**
  - question-to-image similarity: **0.10**
- Promote the candidate with the highest weighted score to Rank-1.

The joint score is:

```text
Score = 0.45 × image-image
      + 0.25 × question-title
      + 0.20 × question-text
      + 0.10 × question-image
```

This lightweight scoring stage is intended to avoid sending all retrieved candidates to the VLM for expensive visual reranking.

### 2. Constrained evidence extraction

The selected Rank-1 article and original question are passed to Qwen2.5-VL-7B-Instruct. The model is prompted to act as a reading-comprehension extractor rather than a free-form answer synthesizer. The implementation requests a short answer and supporting evidence from the retrieved text; if the article does not contain the answer, the extraction stage can return no usable answer.

The code also validates the retrieved evidence and checks whether the extracted answer is grounded in the selected source before it is used by the arbitration stage.

### 3. CTSA: deterministic source arbitration

CTSA routes the final answer into one of three states:

| State | Meaning | Decision |
|---|---|---|
| **Supported** | Retrieved evidence supports the internal answer. | Retain the internal answer. |
| **Contradicted** | Explicit external evidence conflicts with the internal answer. | Use the grounded external answer. |
| **Uncertain** | No explicit, usable supporting evidence is available. | Conservatively fall back to the internal answer. |

The objective is to use external information when it is explicitly supported by the selected evidence, rather than asking the VLM to freely blend conflicting sources.

## System workflow

```text
             Image + Question
                    |
          +---------+----------+
          |                    |
   Parametric path       Retrieval path
   Qwen2.5-VL             SigLIP2 encoder
          |                    |
   Internal answer       FAISS Top-5 search
                               |
                        Fast Cascade scoring
                               |
                         Rank-1 evidence
                               |
                    Constrained extraction
                         with Qwen2.5-VL
                               |
                     External answer + quote
          |                    |
          +---------+----------+
                    |
              CTSA arbitration
                    |
       Supported / Contradicted / Uncertain
                    |
          Deterministic final answer
```

## Models, libraries, and data

### Main models and components

- **Vision-language model:** `Qwen/Qwen2.5-VL-7B-Instruct`
- **Vision-language retrieval encoder:** `google/siglip2-base-patch16-224`
- **Vector search:** FAISS
- **Model runtime:** PyTorch and Hugging Face Transformers
- **Quantization:** 4-bit NF4 through `bitsandbytes` in the reported experimental setup
- **Image handling:** Pillow
- **Data processing and evaluation:** pandas, NumPy

### Dataset

The report describes evaluation on **1,597 rows** from the iNaturalist subset of the Encyclopedic Visual Question Answering (E-VQA) dataset. The worker notebook selects a batch using `BATCH_START` and `BATCH_END` (currently configured for rows **600–800**) and prepares query images and Wikipedia evidence for that worker batch.

The evidence pool is built from Wikipedia article text and associated images. The notebook fetches article content through the Wikipedia API and obtains query images using iNaturalist image IDs, with a Hugging Face dataset API fallback.

**Dataset access and usage:** E-VQA/iNaturalist data, images, and Wikipedia-derived evidence are not bundled in this repository. Obtain and use the source datasets in accordance with their respective terms and licenses.

## Repository files

| File | Purpose |
|---|---|
| `worker-notebook-7b (2).ipynb` | Kaggle worker pipeline: environment setup, batch selection, image/evidence preparation, core implementation setup and verification, baseline execution controls, B4 smoke test and experiment, evaluation, and result export. |
| `final-merger.ipynb` | Finds the B0–B4 worker CSV files in Kaggle input datasets, merges batches, removes duplicate question/image rows, computes aggregate metrics, and writes the final benchmark CSV. |
| `README.md` | Project overview, method, experiment notes, and instructions. |

The worker notebook embeds the consolidated `core_mmrag.py` source as Base64 and writes it into the Kaggle working directory. It also expects the source dataset `appyshek/core-mmrag-full-code` to be attached as a Kaggle input at the path configured in the notebook. The generated core file is therefore not a separate tracked repository file in the uploaded notebook set.

## Experimental setup and execution

The reported experiment used a Kaggle environment with an **NVIDIA Tesla T4 GPU (16 GB VRAM)** and CPU-based FAISS indexing. The Qwen2.5-VL model was loaded with 4-bit NF4 quantization to fit the available GPU memory.

### Run the worker notebook

1. Upload or push this repository to GitHub.
2. Open `worker-notebook-7b (2).ipynb` in Kaggle.
3. Attach the required Kaggle dataset `appyshek/core-mmrag-full-code` as an input, or update `PROJECT_SOURCE` in the notebook to point to your own copy of the required source dataset.
4. Confirm that the E-VQA validation data and any required Kaggle credentials/access are available.
5. Review `BATCH_START`, `BATCH_END`, `TOP_K`, and `RUN_BASELINES` in the setup cells before execution.
6. Run the notebook from top to bottom. It prepares the batch, downloads query images, builds the Wikipedia evidence pool and SigLIP2/FAISS index, and runs the configured experiment.
7. The B4 workflow includes a one-row smoke-test stage before the batch experiment. Inspect the smoke-test trace and checks before relying on the subsequent experiment output.
8. Export the generated result CSV/metrics files so they can be attached as Kaggle input datasets for the merger notebook.

**Important:** The notebook currently sets `RUN_BASELINES = False`, so B0–B3 are skipped unless you deliberately enable them. The notebook's batch settings and comments have evolved during experimentation; check the actual configured values and output row counts before describing a run as a 20-row or 200-row experiment.

### Run the final merger notebook

1. Upload the exported worker result CSV files to one or more Kaggle datasets.
2. Attach all relevant result datasets as inputs to `final-merger.ipynb`.
3. Run the notebook.
4. It searches `/kaggle/input` for files matching `B0_*.csv` through `B4_*.csv`, merges valid files, deduplicates on `row_id` and `question` where those columns exist, and evaluates each method.
5. The merged per-method CSVs and `FINAL_MASTER_BENCHMARK_TABLE.csv` are written under `/kaggle/working`.

### Runtime dependencies

The embedded core imports the following main Python packages:

```bash
pip install torch transformers accelerate bitsandbytes \
    qwen-vl-utils faiss-cpu numpy pandas pillow tqdm requests
```

Install a PyTorch build compatible with the CUDA runtime of the Kaggle environment. The worker notebook also uses the Kaggle environment and its available dataset/API access. Model downloads require access to the Hugging Face model repository.

## Reported results

The project report presents the following aggregate results over **1,597 evaluation rows**:

| Method | Strict EM | Token F1 | Relaxed Accuracy | Avg. latency (s) | Avg. LLM calls |
|---|---:|---:|---:|---:|---:|
| B0 – Parametric Only | 4.01% | 8.63% | 14.39% | 5.07 | 1.00 |
| B1 – Always Retrieve | 13.53% | 28.21% | 46.03% | 17.29 | 2.00 |
| B2 – CoRe-Lite | 10.31% | 22.14% | 36.22% | 28.19 | 2.96 |
| B3 – Adaptive CoRe | 8.80% | 19.63% | 33.07% | 59.00 | 3.93 |
| **B4 – Fast Cascade + CTSA (proposed)** | **24.48%** | **33.67%** | **41.39%** | **26.92** | **2.00** |

According to the report, B4 achieved the highest Strict Exact Match and Token F1 among the evaluated configurations. It also reported a **29.68% error recovery rate**, a **2.44% parametric regression rate**, and **19.35% CTSA contradiction resolution**.

These are the results reported in the project thesis/presentation. They should not be treated as a direct leaderboard comparison with the original CoRe-MMRAG paper, because the implementation, model/retriever setup, training procedure, compute budget, and evaluation setup differ.

## Evaluation metrics

- **Strict Exact Match (EM):** normalized prediction exactly matches a ground-truth answer.
- **Token F1:** harmonic mean of token-level precision and recall.
- **E-VQA Relaxed Accuracy:** relaxed answer matching intended to account for acceptable answer spans and wording variation.
- **Recall@1 / Recall@5:** whether the gold Wikipedia entity is present in the first one or five retrieved candidates.
- **Error Recovery:** cases where the internal answer is incorrect but the final system answer is correct.
- **PRKI Regression:** cases where the internal answer is correct but the final answer becomes incorrect.
- **Average latency:** mean processing time per query.
- **Average LLM calls:** mean number of model calls per query.

The final merger notebook computes aggregate answer metrics from the merged row-level CSV files. Ensure that all intended worker batches are attached and that duplicate rows are handled before interpreting the aggregate table.

## Limitations

- The final answer quality depends on retrieval: if the correct entity is not present in the retrieved candidate set, later stages may not recover it.
- Wikipedia article coverage and wording may not contain an explicit answer for every E-VQA question.
- Model extraction and evidence validation can still fail even when the correct article is retrieved.
- The project uses a resource-constrained implementation and a specific iNaturalist subset; results may differ on other domains or datasets.
- The worker and merger notebooks rely on Kaggle paths, external datasets, generated files, and model downloads. They are not a self-contained one-command local reproduction.

## Team

- **Abhishek Singh** — IIB2023017
- **Gajula Abhiram** — IIB2023016
- **Raj Verma** — IIB2023026

Department of Information Technology, Indian Institute of Information Technology Allahabad.

## References

1. Tian et al., *CoRe-MMRAG: Cross-Source Knowledge Reconciliation for Multimodal RAG*, ACL 2025. The project presentation identifies this as the base paper.
2. Qwen2.5-VL: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
3. SigLIP 2: https://huggingface.co/google/siglip2-base-patch16-224
4. FAISS: https://github.com/facebookresearch/faiss
5. E-VQA dataset: https://huggingface.co/datasets/MVRL/E-VQA
6. iNaturalist: https://www.inaturalist.org/

---

If you use this work, please cite the project report and the original research sources where appropriate.
