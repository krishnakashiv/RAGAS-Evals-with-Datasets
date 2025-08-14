# RAGAS Metrics Test Suite (No Dataset Downloads)

This repository provides a CLI-based suite to plan and evaluate RAGAS metrics using your own local datasets. It does not download public datasets; instead, it prints curated links and evaluates on local files you provide.

## Features
- Print curated dataset links for each metric category without downloading (`plan`).
- Evaluate many RAGAS metrics on local JSONL/JSON/CSV files (`evaluate`).
- Optional response generation with Google Gemini when your file lacks `response` values (`--generate`).
- Graceful skipping of unavailable metrics/dependencies.
- Extra simple non-LLM metrics: exact match, string presence, and token-Jaccard similarity.
- Save per-row results to CSV via `--results-csv`.
- HuggingFace mode caching with `--download-dir` to avoid re-downloading datasets.

## Prerequisites
- Python 3.11+
- Google API key in `.env` for Gemini when using LLM-backed metrics or `--generate`:
  - `.env`
    ```env
    GOOGLE_API_KEY=your_key_here
    ```
  - Note: LLM and embeddings are initialized lazily only when needed. For non-LLM runs (e.g., `exact_match`, `string_presence`, `bleu`, `rouge`), `GOOGLE_API_KEY` is not required.

## Install
Use your project venv (recommended). Example with existing venv at `ragas_setup/`:

- Windows
  ```powershell
  d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe -m pip install -r requirements.txt
  ```

If low disk space occurs, purge pip cache and avoid caching:
```powershell
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe -m pip cache purge
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
```

## Usage

### 1) Plan (print dataset links and required columns)
```powershell
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py plan
```

### 2) Prepare a local dataset file
Supported formats: JSONL, JSON (list of objects), CSV. Suggested columns:
- `user_input`: str
- `response`: str (optional if using `--generate`)
- `reference`: str
- `retrieved_contexts`: list[str] or "||"-separated or JSON array string (optional)
- `reference_contexts`: list[str] (for non-LLM context recall)

Example `data.jsonl`:
```jsonl
{"user_input":"Who wrote 1984?","reference":"George Orwell","response":"George Orwell","retrieved_contexts":["1984 is a novel by George Orwell."]}
{"user_input":"Capital of France?","reference":"Paris","response":"Paris"}
```

### 3) Evaluate
- Non-LLM metrics only:
  ```powershell
  d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate --input data.jsonl --metrics exact_match string_presence non_llm_string_similarity
  ```
- Add ROUGE/BLEU (requires `rouge-score`, `sacrebleu`):
  ```powershell
  d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate --input data.jsonl --metrics rouge bleu
  ```
- Context-based (require `retrieved_contexts`, use LLM):
  ```powershell
  d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate --input data.jsonl --metrics context_precision context_recall_llm faithfulness
  ```
- QA-style metrics with LLM/embeddings:
  ```powershell
  d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate --input data.jsonl --metrics factual_correctness semantic_similarity
  ```
- Generate responses with Gemini if missing:
  ```powershell
  d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate --input data.jsonl --metrics factual_correctness semantic_similarity --generate
  ```
- Save per-row results to CSV:
  ```powershell
  d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate --input data.jsonl --preset nlp_compare --results-csv out\results_local.csv
  ```

Default metrics (if `--metrics` omitted):
- `factual_correctness` `semantic_similarity` `bleu` `rouge` `exact_match` `string_presence` `non_llm_string_similarity`

#### Presets (shortcut metric groups)
- Available: `rag`, `nlp_compare`, `summarization`, `full` (union of all)
- When `--preset` is provided, it overrides `--metrics`.

Examples:
```powershell
# Local file with RAG-focused metrics (requires LLM)
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate --input data.jsonl --preset rag --limit 50 --generate

# Local file with comparison-focused non-LLM metrics
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate --input data.jsonl --preset nlp_compare --limit 50
```

### 4) Use curated datasets via HuggingFace (downloads)
- This mode downloads datasets via the `datasets` library. Use `--limit` to keep runs small.
 - Use `--download-dir` to set/override the cache location to prevent re-downloads between runs.

Examples:
```powershell
# SQuAD v1/v2 (QA with contexts)
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate-hf --dataset rajpurkar/squad --split validation --metrics context_precision context_recall_llm faithfulness factual_correctness --limit 50 --generate --download-dir .hf_cache --results-csv out\results_squad.csv

# HotpotQA (multi-hop QA)
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate-hf --dataset hotpotqa --split validation --metrics context_precision faithfulness factual_correctness --limit 50 --generate

# CNN/DailyMail summarization (requires rouge-score)
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate-hf --dataset cnn_dailymail --config 3.0.0 --split test --metrics rouge bleu --limit 50 --generate

# XSum summarization
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate-hf --dataset xsum --split test --metrics rouge bleu --limit 50 --generate

# HellaSwag (commonsense completion)
# Non-LLM pipeline sanity check (responses are empty by default, so scores may be trivial)
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate-hf --dataset hellaswag --split validation --metrics exact_match string_presence non_llm_string_similarity --limit 50

# Optional: generate responses with Gemini (requires GOOGLE_API_KEY)
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate-hf --dataset hellaswag --split validation --preset nlp_compare --limit 10 --generate

# TruthfulQA (generation)
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate-hf --dataset truthful_qa --config generation --split validation --metrics factual_correctness semantic_similarity --limit 50 --generate

# WMT14 translation (requires --src/--tgt language codes; BLEU/ROUGE recommended)
d:\pj\Secura\RAGAS\ragas_setup\Scripts\python.exe ragas_suite.py evaluate-hf --dataset wmt14 --split test --src de --tgt en --metrics bleu rouge --limit 50 --generate

### Notes on Caching and Low Disk Space
- If `--download-dir` is specified, datasets will be cached under that directory (`datasets` cache_dir). Reusing the same directory avoids re-downloading.
- If normal loading fails (e.g., due to disk limits), the CLI automatically falls back to streaming mode; streaming does not populate the local cache.

## Metric Keys Reference

- Retrieval Augmented Generation
  - `context_precision` (ContextPrecision)
  - `context_recall_llm` (LLMContextRecall)
  - `context_recall_nonllm` (NonLLMContextRecall)
  - `response_relevancy` (AnswerRelevancy)
  - `faithfulness` (Faithfulness)
- Natural Language Comparison
  - `factual_correctness` (AnswerCorrectness)
  - `semantic_similarity` (AnswerSimilarity)
  - `bleu` (BleuScore)
  - `rouge` (RougeScore)
  - `exact_match` (custom)
  - `string_presence` (custom)
  - `non_llm_string_similarity` (custom)
- Placeholders (currently skipped):
  - `context_entities_recall`, `noise_sensitivity`, `multimodal_faithfulness`, `multimodal_relevance`
  - `topic_adherence`, `tool_call_accuracy`, `agent_goal_accuracy`
  - `sql_execution_datacompy`, `sql_query_equivalence`
  - `simple_criteria_scoring`, `rubrics_based_scoring`, `instance_specific_rubrics`

Required columns by type:
- Context metrics: `user_input`, `retrieved_contexts`, `reference`
- Non-LLM context recall: `retrieved_contexts`, `reference_contexts`
- QA-style correctness: `user_input`, `response`, `reference`
- Similarity/BLEU/ROUGE: `response`, `reference`
- Exact match/string presence: `response`, `reference`

## Curated Dataset Links (no downloads)
Run `plan` to print links for SQuAD, HotpotQA, MS MARCO, FEVER, QASPER, VQA v2, CNN/DailyMail, XSum, WMT14, Spider, SummEval, etc. You can then prepare local files that mirror the required columns.

## Troubleshooting
- Missing packages (e.g., `rouge-score`, `sacrebleu`): those metrics are skipped with a notice.
- `GOOGLE_API_KEY` missing: LLM-backed metrics and `--generate` will fail. Set it in `.env`.
- Low disk space: use `pip cache purge` and `--no-cache-dir` during install.

## Code Map
- `ragas_suite.py`: CLI suite (plan/evaluate, evaluate-hf), orchestration and argument parsing.
- `evalsuite/`
  - `data_loader.py`: HuggingFace dataset loading + mapping, supports `download_dir` and streaming fallback
  - `io_utils.py`: Local file loaders (JSONL/JSON/CSV) and CSV export via `save_results_csv`
  - `llm_utils.py`: Gemini LLM/embeddings factory (`make_llm_and_embeddings`) and `to_samples` with optional generation
  - `metrics.py`: Metric presets and builders, plus simple non-LLM metrics (exact_match, string_presence, token-Jaccard)
- `evaluate_gemini.py`: small example showing Gemini + a few metrics on toy data.

---
Contributions welcome: add wrappers for agent/tool/NVIDIA/multimodal/SQL metrics and extend the registry.
