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

The worker notebook expects a supporting Kaggle dataset to be attached as an input. The supplied `Project_Support_folder.zip` contains a `student_core_project/` folder with the project support files, including `requirements_colab.txt`, the source-code folder, documentation, and a supporting notebook. In the worker notebook currently committed here, the consolidated `core_mmrag.py` is embedded in the notebook itself; the external Kaggle dataset is specifically read to install the packages listed in `student_core_project/requirements_colab.txt`. The notebook writes its working copy of the core implementation under `/kaggle/working/student_core_project/`.

## Run the notebooks

The notebooks are designed for **Kaggle**, not as a one-command local run. They expect Kaggle input datasets, a GPU runtime for the vision-language model, and network access to download the validation data, model weights, and images.

### A. Prepare Kaggle

1. Sign in to [Kaggle](https://www.kaggle.com/).
2. Open the uploaded `worker-notebook-7b (2).ipynb` notebook (or create a new Kaggle notebook and import this file).
3. Create your own Kaggle dataset for the support files:
   - Download `Project_Support_folder.zip` shared with you.
   - Extract the ZIP on your computer. It contains the folder `student_core_project/`.
   - On Kaggle, choose **Create → New Dataset**, then upload the extracted `student_core_project` folder while preserving its folder name and internal structure. Do not upload only the ZIP if that leaves the notebook unable to see the extracted folder and files.
   - Give the dataset a clear name, for example `core-mmrag-full-code`, and publish/create it.
4. Copy the URL of the Kaggle dataset you created. It will look similar to:
   `https://www.kaggle.com/datasets/<your-kaggle-username>/core-mmrag-full-code`
5. In your Kaggle worker notebook, open the setup cell and replace the existing `appyshek/core-mmrag-full-code` owner/dataset slug with your own Kaggle username and dataset slug. For example:

   ```python
   PROJECT_SOURCE = Path(
       "/kaggle/input/datasets/<your-kaggle-username>/core-mmrag-full-code/student_core_project"
   )
   ```

   Use the actual folder path shown under **Add Input** in your Kaggle notebook if Kaggle displays a different path.
6. In the notebook's **Add Input** panel, attach the support dataset you just created. Confirm that this path exists:

   ```text
   /kaggle/input/datasets/<your-kaggle-username>/core-mmrag-full-code/student_core_project/requirements_colab.txt
   ```

7. Make sure your Kaggle account can access the support dataset and that the notebook has Internet enabled where Kaggle permits it. The notebook downloads the E-VQA validation CSV and query/evidence images during execution.
8. Select a GPU accelerator, preferably **NVIDIA Tesla T4 (16 GB)** to match the reported environment. Availability depends on Kaggle account quotas and current platform limits.

**Kaggle support dataset link:** Add your published dataset URL here after creating it: `https://www.kaggle.com/datasets/<your-kaggle-username>/core-mmrag-full-code`.

### B. Configure the worker notebook

Before running all cells, review the configuration cells near the beginning of `worker-notebook-7b (2).ipynb`.

The current notebook defaults include:

```python
BATCH_START = 600
BATCH_END = 800
MEMBER_TAG = "lead_batch_1400_1600"
TOP_K = 5
RUN_BASELINES = False
```

- `BATCH_START` and `BATCH_END` select the slice of the shuffled iNaturalist validation rows assigned to this worker. For a different worker or a fresh run, change them to the intended non-overlapping range.
- Set `MEMBER_TAG` to a unique, descriptive label for the output batch. Keep it consistent with the range you are running; the current default tag text does not match the `600–800` range.
- `TOP_K` controls the number of retrieved candidates considered by the Fast Cascade stage.
- `RUN_BASELINES` is currently `False`. With this setting, B0–B3 execution cells are skipped. Set it to `True` only if you intend to run those baseline experiments as well and have checked their runtime and GPU requirements.

**Important implementation note:** the notebook's batch cell sets `PILOT_N = BATCH_END - BATCH_START`, overriding the earlier initial value of `20`. With the checked-in defaults (`600` and `800`), the worker processes a 200-row slice. Some output filenames still contain `_20`; do not assume the suffix is the actual number of processed rows. Check the printed row count and the generated CSV before reporting the run size.

### C. Execute the worker notebook

1. Run the notebook from the first cell, in order. Do not skip setup cells: they install packages from the attached project's `requirements_colab.txt`, download `val.csv`, validate the required E-VQA columns, select the iNaturalist rows, and prepare query images.
2. Continue through the evidence-pool and retrieval preparation cells. These create the batch manifest, Wikipedia evidence data, and SigLIP2/FAISS index inputs.
3. The notebook copies and patches the project core implementation in the Kaggle working directory, then checks implementation invariants.
4. Run the B4 smoke-test cell and inspect its trace and checks before running the batch experiment. **The current notebook prints the smoke-test checks, but the exception that would stop execution on failed checks is commented out.** Treat a failed check as a reason to stop and investigate rather than continuing.
5. Run the B4 experiment cell. It invokes `core_mmrag.py` in `cascade_ctsa` mode with `TOP_K` and the configured `PILOT_N`.
6. Inspect the generated CSV, trace, and metrics under `/kaggle/working/student_core/results/`.
7. Run the result-packaging/export cells at the end if you need to download the worker outputs or publish them as a Kaggle dataset. The notebook creates a ZIP under `/kaggle/working` and includes Kaggle dataset-upload code; review the target dataset name and your Kaggle credentials before using the upload cell.

Typical worker artifacts are written under:

```text
/kaggle/working/
├── student_core_project/
│   └── core_mmrag.py
└── student_core/
    ├── data/
    │   ├── val.csv
    │   ├── evqa_subset_inat20.csv
    │   ├── inat20_image_manifest.csv
    │   ├── evqa_manifest.csv
    │   ├── evidence_pilot.jsonl
    │   └── siglip_index_pilot/
    └── results/
        ├── B4_cascade_ctsa_20.csv
        └── B4_trace_row_0.json
```

The exact files present depend on which cells and experiment modes you run.

### D. Run the final merger notebook

`final-merger.ipynb` combines worker CSV outputs; it does not run the VLM or recreate missing worker experiments.

1. Open `final-merger.ipynb` in Kaggle.
2. Use **Add Input** to attach every Kaggle dataset containing the worker result CSVs you want to include. The merger searches recursively under `/kaggle/input` for filenames matching `B0_*.csv`, `B1_*.csv`, ..., `B4_*.csv`.
3. Make sure the attached files are real result CSVs with the expected prediction columns (including `internal_answer`, `final_answer`, and `gold_answer`). The notebook ignores smoke-test/master files and skips dummy placeholder rows.
4. Run the notebook from top to bottom.
5. Review the merged row counts and benchmark table. The notebook deduplicates using `row_id` and `question` when both columns are present.
6. Download the outputs from the Kaggle `/kaggle/working` panel:
   - `B0_MASTER_MERGED_<N>.csv` through `B4_MASTER_MERGED_<N>.csv` for each method found.
   - `FINAL_MASTER_BENCHMARK_TABLE.csv` for the combined comparison.

If a method's CSV is not attached, the merger reports that no file was found for that method and omits it from the final table. Attach all intended worker batches before treating the result as a full-dataset benchmark.

### E. Running locally

A direct local run is **not currently documented as a supported path** by these notebooks. They use Kaggle-specific paths such as `/kaggle/input` and `/kaggle/working`, and the worker expects an external Kaggle project-source dataset. To run outside Kaggle, you would first need to obtain the source dataset, adapt those paths, configure a compatible GPU/CUDA environment and model access, and provide the required E-VQA/iNaturalist and Wikipedia-derived data. The package list is supplied by the external `requirements_colab.txt`; the notebook does not provide a standalone, repository-root `requirements.txt`.

### Runtime dependencies and environment

The worker installs packages from `student_core_project/requirements_colab.txt` in the attached Kaggle support dataset. The support ZIP also includes standalone source files under `student_core_project/code/`, documentation, and a supporting notebook. The worker notebook in this repository embeds its own consolidated core implementation, so its external support-dataset dependency is the requirements file and the expected support-folder layout. Use the supplied requirements file rather than assuming a hand-written package list will exactly reproduce the notebook environment.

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

These are the results reported in the project thesis/presentation. They are not automatically reproduced by running the checked-in worker notebook with its default settings: the current notebook defaults to `RUN_BASELINES = False` and runs a configurable worker batch. In addition, some notebook cells contain restored/historical baseline metric files and placeholder CSV-generation logic. For a fresh, reproducible B0–B4 comparison, verify that each method was genuinely executed and that the merger is using genuine row-level outputs from all intended batches.

They should not be treated as a direct leaderboard comparison with the original CoRe-MMRAG paper, because the implementation, model/retriever setup, training procedure, compute budget, and evaluation setup differ.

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
