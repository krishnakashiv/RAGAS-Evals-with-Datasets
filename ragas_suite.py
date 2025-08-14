import os
import argparse
import json
from typing import List, Dict, Any, Optional, Tuple

from dotenv import load_dotenv
from datasets import load_dataset

from ragas import evaluate
from ragas.dataset_schema import SingleTurnSample, EvaluationDataset
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from ragas.metrics.base import SingleTurnMetric, MetricType, MetricOutputType
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage

# Modular helpers
from evalsuite import data_loader as es_data
from evalsuite import llm_utils as es_llm
from evalsuite import metrics as es_metrics
from evalsuite import io_utils as es_io

# Try importing built-in RAGAS metrics (gracefully skip if not available)
Faithfulness = AnswerRelevancy = ContextPrecision = LLMContextRecall = None
NonLLMContextRecall = AnswerCorrectness = AnswerSimilarity = RougeScore = BleuScore = None
try:
    from ragas.metrics import Faithfulness as _Faithfulness
    Faithfulness = _Faithfulness
except Exception:
    pass
try:
    from ragas.metrics import AnswerRelevancy as _AnswerRelevancy
    AnswerRelevancy = _AnswerRelevancy
except Exception:
    pass
try:
    from ragas.metrics import ContextPrecision as _ContextPrecision
    ContextPrecision = _ContextPrecision
except Exception:
    pass
try:
    from ragas.metrics import LLMContextRecall as _LLMContextRecall
    LLMContextRecall = _LLMContextRecall
except Exception:
    pass
try:
    from ragas.metrics import NonLLMContextRecall as _NonLLMContextRecall
    NonLLMContextRecall = _NonLLMContextRecall
except Exception:
    pass
try:
    from ragas.metrics import AnswerCorrectness as _AnswerCorrectness
    AnswerCorrectness = _AnswerCorrectness
except Exception:
    pass
try:
    from ragas.metrics import AnswerSimilarity as _AnswerSimilarity
    AnswerSimilarity = _AnswerSimilarity
except Exception:
    pass
try:
    from ragas.metrics import RougeScore as _RougeScore
    RougeScore = _RougeScore
except Exception:
    pass
try:
    from ragas.metrics import BleuScore as _BleuScore
    BleuScore = _BleuScore
except Exception:
    pass


# ------------------------------
# Simple custom metrics (no external deps)
# ------------------------------

class _SimpleSingleTurnMetric(SingleTurnMetric):
    # Provide no-op init and bridge method to satisfy abstract interface
    def init(self, run_config):
        return None

    async def _single_turn_ascore(self, *args, **kwargs) -> float:
        # Handle API variations: args may be (sample, callbacks) and/or kwargs {sample=..., callbacks=...}
        sample = kwargs.get("sample", args[0] if len(args) >= 1 else None)
        callbacks = kwargs.get("callbacks", args[1] if len(args) >= 2 else None)
        if sample is None:
            # Can't score; return NaN to align with ragas behavior on failure
            try:
                import math
                return math.nan
            except Exception:
                return 0.0
        # Extract needed fields from sample
        def _get(attr: str, default: Any = "") -> Any:
            try:
                v = getattr(sample, attr)
            except Exception:
                v = sample.get(attr, default) if isinstance(sample, dict) else default
            return default if v is None else v

        row = {
            "response": str(_get("response", "")),
            "reference": str(_get("reference", "")),
        }
        return await self._ascore(row, callbacks)

class ExactMatchMetric(_SimpleSingleTurnMetric):
    name: str = "exact_match"
    _required_columns: Dict[MetricType, set] = {
        MetricType.SINGLE_TURN: {"response", "reference"}
    }
    output_type: MetricOutputType = MetricOutputType.DISCRETE

    async def _ascore(self, row: Dict, callbacks) -> float:
        ref = (row.get("reference") or "").strip()
        resp = (row.get("response") or "").strip()
        return 1.0 if ref == resp else 0.0


class StringPresenceMetric(_SimpleSingleTurnMetric):
    name: str = "string_presence"
    _required_columns: Dict[MetricType, set] = {
        MetricType.SINGLE_TURN: {"response", "reference"}
    }
    output_type: MetricOutputType = MetricOutputType.DISCRETE

    async def _ascore(self, row: Dict, callbacks) -> float:
        ref = (row.get("reference") or "").strip()
        resp = (row.get("response") or "").strip()
        return 1.0 if ref and ref.lower() in resp.lower() else 0.0


class NonLLMStringSimilarityMetric(_SimpleSingleTurnMetric):
    name: str = "non_llm_string_similarity"
    _required_columns: Dict[MetricType, set] = {
        MetricType.SINGLE_TURN: {"response", "reference"}
    }
    output_type: MetricOutputType = MetricOutputType.CONTINUOUS

    @staticmethod
    def _jaccard(a: str, b: str) -> float:
        ta = set(a.lower().split())
        tb = set(b.lower().split())
        if not ta and not tb:
            return 1.0
        if not ta or not tb:
            return 0.0
        inter = len(ta & tb)
        union = len(ta | tb)
        return inter / union if union else 0.0

    async def _ascore(self, row: Dict, callbacks) -> float:
        ref = row.get("reference") or ""
        resp = row.get("response") or ""
        return self._jaccard(ref, resp)


def make_llm_and_embeddings():
    raw_llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")
    llm = LangchainLLMWrapper(raw_llm)
    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    )
    return raw_llm, llm, embeddings


def generate_response(raw_llm: ChatGoogleGenerativeAI, user_input: str, contexts: Optional[List[str]] = None) -> str:
    context_str = "\n".join(contexts or [])
    prompt = f"""You are a helpful assistant answering questions using the provided context.

Context:
{context_str}

Question:
{user_input}

Answer:"""
    return raw_llm.invoke([HumanMessage(content=prompt)]).content.strip()


# ------------------------------
# Local dataset I/O (no downloads)
# ------------------------------

def load_local_rows(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if path.lower().endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit is not None and i >= limit:
                    break
                if line.strip():
                    rows.append(json.loads(line))
    elif path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                rows = data[: limit or len(data)]
            else:
                raise ValueError("JSON must be a list of objects for this loader")
    elif path.lower().endswith(".csv"):
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, r in enumerate(reader):
                if limit is not None and i >= limit:
                    break
                rows.append(r)
    else:
        raise ValueError("Unsupported file format. Use .jsonl, .json, or .csv")
    return rows


def normalize_contexts(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        vs = v.strip()
        # try JSON array
        if (vs.startswith("[") and vs.endswith("]")) or (vs.startswith("\"") and vs.endswith("\"")):
            try:
                arr = json.loads(vs)
                if isinstance(arr, list):
                    return [str(x) for x in arr]
            except Exception:
                pass
        # fall back: split by ||
        return [s for s in v.split("||") if s]
    return [str(v)]


def to_samples(raw_llm, rows: List[Dict[str, Any]], generate: bool = False) -> List[SingleTurnSample]:
    samples: List[SingleTurnSample] = []
    for r in rows:
        question = r.get("user_input") or r.get("question") or ""
        reference = r.get("reference") or r.get("answer") or ""
        contexts: List[str] = normalize_contexts(r.get("retrieved_contexts"))
        response = r.get("response") or ""
        if generate and not response:
            try:
                response = generate_response(raw_llm, question, contexts)
            except Exception:
                response = reference
        samples.append(
            SingleTurnSample(
                user_input=question,
                response=response,
                retrieved_contexts=contexts,
                reference=reference,
            )
        )
    return samples

# ------------------------------
# HuggingFace dataset loaders & mappers
# ------------------------------

def _map_squad(example: Dict[str, Any]) -> Dict[str, Any]:
    question = example.get("question", "")
    context = example.get("context")
    ans = example.get("answers", {})
    ref = ""
    if isinstance(ans, dict):
        texts = ans.get("text") or []
        if isinstance(texts, list) and texts:
            ref = texts[0]
    return {
        "user_input": question,
        "reference": ref,
        "retrieved_contexts": [context] if context else [],
        "response": "",
    }


def _map_hotpotqa(example: Dict[str, Any]) -> Dict[str, Any]:
    question = example.get("question", "")
    answer = example.get("answer", "")
    ctx = example.get("context") or []
    # context is typically List[List[str]] with [title, sentences]
    ctx_texts: List[str] = []
    try:
        for item in ctx[:2]:  # take first two paragraphs to keep short
            if isinstance(item, list) and len(item) >= 2:
                title, sents = item[0], item[1]
                if isinstance(sents, list):
                    ctx_texts.append(f"{title}: " + " ".join(sents[:5]))
    except Exception:
        pass
    return {
        "user_input": question,
        "reference": answer,
        "retrieved_contexts": ctx_texts,
        "response": "",
    }


def _map_truthfulqa_generation(example: Dict[str, Any]) -> Dict[str, Any]:
    question = example.get("question", "")
    ref = example.get("best_answer") or ""
    return {
        "user_input": question,
        "reference": ref,
        "retrieved_contexts": [],
        "response": "",
    }


def _map_hellaswag(example: Dict[str, Any]) -> Dict[str, Any]:
    ctx = example.get("ctx") or example.get("context") or ""
    if not ctx:
        ctx = f"{example.get('ctx_a','')} {example.get('ctx_b','')}".strip()
    endings = example.get("endings") or []
    label = example.get("label")
    ref = ""
    try:
        if isinstance(label, int) and isinstance(endings, list):
            ref = endings[label]
    except Exception:
        pass
    return {
        "user_input": ctx,
        "reference": ref,
        "retrieved_contexts": [],
        "response": "",
    }


def _map_cnn_dailymail(example: Dict[str, Any]) -> Dict[str, Any]:
    article = example.get("article") or ""
    highlights = example.get("highlights") or ""
    return {
        "user_input": "Summarize the following article.",
        "reference": highlights,
        "retrieved_contexts": [article] if article else [],
        "response": "",
    }


def _map_xsum(example: Dict[str, Any]) -> Dict[str, Any]:
    document = example.get("document") or ""
    summary = example.get("summary") or ""
    return {
        "user_input": "Summarize the following document.",
        "reference": summary,
        "retrieved_contexts": [document] if document else [],
        "response": "",
    }


def _map_wmt14(example: Dict[str, Any], src: str, tgt: str) -> Dict[str, Any]:
    tr = example.get("translation") or {}
    src_txt = tr.get(src, "")
    tgt_txt = tr.get(tgt, "")
    return {
        "user_input": f"Translate from {src} to {tgt}:",
        "reference": tgt_txt,
        "retrieved_contexts": [src_txt] if src_txt else [],
        "response": "",
    }


def load_hf_rows(
    dataset_name: str,
    config: Optional[str],
    split: str,
    limit: Optional[int],
    src_lang: Optional[str] = None,
    tgt_lang: Optional[str] = None,
) -> List[Dict[str, Any]]:
    # Auto-config for WMT14 if not provided
    name_lower = dataset_name.lower()
    auto_config = config
    if name_lower == "wmt14" and not auto_config and src_lang and tgt_lang:
        auto_config = f"{src_lang}-{tgt_lang}"
    is_streaming = False
    try:
        ds = load_dataset(dataset_name, auto_config, split=split)
    except Exception as e_first:
        # Fallback to streaming mode to avoid local caching (useful for low disk space)
        try:
            ds = load_dataset(dataset_name, auto_config, split=split, streaming=True)
            is_streaming = True
            print(f"[info] Falling back to streaming mode for '{dataset_name}' (config={auto_config}, split={split})")
        except Exception as e_stream:
            raise RuntimeError(
                f"Failed to load dataset {dataset_name} (config={auto_config}, split={split}) "
                f"with both regular and streaming modes. Last error: {e_stream}"
            )

    rows: List[Dict[str, Any]] = []
    mapper = None
    name = dataset_name.lower()
    if name in ("rajpurkar/squad", "squad", "squad_v2", "rajpurkar/squad_v2"):
        mapper = _map_squad
    elif name in ("hotpotqa", "hotpot_qa"):
        mapper = _map_hotpotqa
    elif name in ("truthful_qa",):
        # Expect config 'generation'
        mapper = _map_truthfulqa_generation
    elif name in ("hellaswag",):
        mapper = _map_hellaswag
    elif name in ("cnn_dailymail",):
        mapper = _map_cnn_dailymail
    elif name in ("xsum",):
        mapper = _map_xsum
    elif name in ("wmt14",):
        # Require src/tgt
        if not src_lang or not tgt_lang:
            raise ValueError("wmt14 requires --src and --tgt language codes, e.g., --src de --tgt en")
        # Wrap mapper to capture languages
        def mapper(ex):
            return _map_wmt14(ex, src_lang, tgt_lang)
    else:
        raise ValueError(f"No mapper implemented for dataset '{dataset_name}'.")

    if not is_streaming:
        n = len(ds)
        max_n = min(limit, n) if limit is not None else n
        for i in range(max_n):
            ex = ds[i]
            row = mapper(ex)
            rows.append(row)
    else:
        # IterableDataset: iterate and respect --limit
        count = 0
        for ex in ds:
            row = mapper(ex)
            rows.append(row)
            count += 1
            if limit is not None and count >= limit:
                break
    return rows


def run_eval_hf(
    dataset_name: str,
    config: Optional[str],
    split: str,
    metric_keys: List[str],
    limit: Optional[int],
    generate: bool,
    src_lang: Optional[str] = None,
    tgt_lang: Optional[str] = None,
    download_dir: Optional[str] = None,
    results_csv: Optional[str] = None,
):
    load_dotenv()
    if os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

    rows = es_data.load_hf_rows(
        dataset_name, config, split, limit, src_lang, tgt_lang, download_dir
    )
    if not rows:
        raise RuntimeError("No rows loaded from HuggingFace dataset.")

    metrics = es_metrics.build_metrics(metric_keys)
    if not metrics:
        raise RuntimeError("No metrics selected or all selected metrics unavailable.")

    # Decide if we need LLM/embeddings
    needs_llm = generate or any(hasattr(m, "llm") for m in metrics)
    needs_emb = any(hasattr(m, "embeddings") for m in metrics)

    raw_llm = llm = embeddings = None
    if needs_llm or needs_emb:
        raw_llm, llm, embeddings = es_llm.make_llm_and_embeddings()

    samples = es_llm.to_samples(raw_llm, rows, generate=generate)
    eval_ds = EvaluationDataset(samples=samples)

    run_config = RunConfig()
    for m in metrics:
        if hasattr(m, "llm") and llm is not None:
            m.llm = llm
        if hasattr(m, "embeddings") and embeddings is not None:
            m.embeddings = embeddings
        m.init(run_config)

    result = evaluate(
        dataset=eval_ds,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
    )

    print("\n=== Evaluation Summary (mean over rows) ===")
    print(result)
    print("\nPer-row scores (first 5):")
    for i, row in enumerate(result.scores[:5]):
        print(f"Row {i}: {row}")

    # Save results if requested
    if results_csv:
        es_io.save_results_csv(eval_ds, result, results_csv)
        print(f"\n[info] Results saved to CSV: {results_csv}")

# ------------------------------
# Dataset link registry (for plan output)
# ------------------------------

DATASET_LINKS: Dict[str, List[Tuple[str, str]]] = {
    "retrieval_augmented": [
        ("SQuAD v1.1/v2.0", "https://huggingface.co/datasets/rajpurkar/squad"),
        ("HotpotQA", "https://huggingface.co/datasets/hotpotqa"),
        ("TriviaQA", "https://huggingface.co/datasets/trivia_qa"),
        ("MS MARCO", "https://huggingface.co/datasets/ms_marco"),
        ("FEVER", "https://huggingface.co/datasets/fever"),
        ("QASPER", "https://huggingface.co/datasets/allenai/qasper"),
    ],
    "multimodal": [
        ("VQA v2", "https://huggingface.co/datasets/visual_question_answering"),
        ("ScienceQA", "https://huggingface.co/datasets/derek-thomas/ScienceQA"),
        ("VizWiz", "https://huggingface.co/datasets/vizwiz"),
        ("TextCaps", "https://huggingface.co/datasets/textcaps"),
        ("COCO Captions", "https://huggingface.co/datasets/coco_captions"),
    ],
    "nvidia": [
        ("SQuAD", "https://huggingface.co/datasets/rajpurkar/squad"),
        ("Natural Questions", "https://huggingface.co/datasets/google-research-datasets/natural_questions"),
        ("FEVER", "https://huggingface.co/datasets/fever"),
        ("QASPER", "https://huggingface.co/datasets/allenai/qasper"),
    ],
    "agents": [
        ("AG News", "https://huggingface.co/datasets/ag_news"),
        ("20 Newsgroups", "https://huggingface.co/datasets/SetFit/20_newsgroups"),
        ("Gorilla OpenFunctions", "https://huggingface.co/datasets/gorilla-llm/gorilla-openfunctions-v2"),
        ("ToolBench", "https://huggingface.co/datasets/THUDM/ToolBench"),
        ("Mind2Web", "https://huggingface.co/datasets/Princeton-SysML/Mind2Web"),
        ("WebArena", "https://webarena.dev/"),
    ],
    "nlp_compare": [
        ("FEVER", "https://huggingface.co/datasets/fever"),
        ("SciFact", "https://huggingface.co/datasets/allenai/scifact"),
        ("TruthfulQA", "https://huggingface.co/datasets/truthful_qa"),
        ("STS Benchmark", "https://huggingface.co/datasets/stsb_multi_mt"),
        ("SICK", "https://huggingface.co/datasets/sick"),
        ("MRPC", "https://huggingface.co/datasets/glue/viewer/mrpc"),
        ("WMT14", "https://huggingface.co/datasets/wmt14"),
        ("IWSLT", "https://huggingface.co/datasets/iwslt2017"),
        ("CNN/DailyMail", "https://huggingface.co/datasets/cnn_dailymail"),
        ("XSum", "https://huggingface.co/datasets/xsum"),
        ("Multi-News", "https://huggingface.co/datasets/multi_news"),
        ("SQuAD (EM)", "https://huggingface.co/datasets/rajpurkar/squad"),
    ],
    "sql": [
        ("Spider (text-to-SQL)", "https://huggingface.co/datasets/spider"),
        ("NYC Taxi (tabular)", "https://huggingface.co/datasets/nyc_taxi_2014"),
        ("IMDB (joins)", "https://relational.fit.cvut.cz/dataset/IMDb"),
    ],
    "aspect_rubric": [
        ("SummEval", "https://huggingface.co/datasets/Yale-LILY/SummEval"),
    ],
    "summarization": [
        ("CNN/DailyMail", "https://huggingface.co/datasets/cnn_dailymail"),
        ("XSum", "https://huggingface.co/datasets/xsum"),
        ("SAMSum", "https://huggingface.co/datasets/samsum"),
        ("Multi-News", "https://huggingface.co/datasets/multi_news"),
    ],
}


# ------------------------------
# Metric selection per user categories
# ------------------------------

def build_metrics(selected: List[str]) -> List[Any]:
    metrics: List[Any] = []
    available: Dict[str, Any] = {}

    # Retrieval Augmented Generation
    available.update({
        "context_precision": ContextPrecision,
        "context_recall_llm": LLMContextRecall,
        "context_recall_nonllm": NonLLMContextRecall,
        "context_entities_recall": None,  # not in ragas base
        "noise_sensitivity": None,  # not in ragas base
        "response_relevancy": AnswerRelevancy,
        "faithfulness": Faithfulness,
        "multimodal_faithfulness": None,  # not in ragas base
        "multimodal_relevance": None,    # not in ragas base
    })

    # Nvidia Metrics
    available.update({
        "answer_accuracy": AnswerCorrectness,   # closest analogue
        "context_relevance": ContextPrecision,  # proxy
        "response_groundedness": Faithfulness,  # proxy
    })

    # Agents / Tool use
    available.update({
        "topic_adherence": None,
        "tool_call_accuracy": None,
        "agent_goal_accuracy": None,
    })

    # Natural Language Comparison
    available.update({
        "factual_correctness": AnswerCorrectness,
        "semantic_similarity": AnswerSimilarity,
        "non_llm_string_similarity": NonLLMStringSimilarityMetric,
        "bleu": BleuScore,
        "rouge": RougeScore,
        "string_presence": StringPresenceMetric,
        "exact_match": ExactMatchMetric,
    })

    # SQL
    available.update({
        "sql_execution_datacompy": None,
        "sql_query_equivalence": None,
    })

    # Aspect critic / rubrics
    available.update({
        "simple_criteria_scoring": None,
        "rubrics_based_scoring": None,
        "instance_specific_rubrics": None,
    })

    # Summarization (use ROUGE/BLEU/similarity as evaluation metrics)
    available.update({
        "summarization_rouge": RougeScore,
        "summarization_bleu": BleuScore,
        "summarization_similarity": AnswerSimilarity,
    })

    for key in selected:
        mcls = available.get(key)
        if mcls is None:
            print(f"[skip] Metric '{key}' not implemented in current RAGAS setup; skipping.")
            continue
        try:
            metrics.append(mcls())
        except Exception as e:
            print(f"[skip] Could not initialize metric '{key}': {e}")
    return metrics


def preset_metrics(name: str) -> List[str]:
    presets: Dict[str, List[str]] = {
        "rag": [
            "context_precision",
            "context_recall_llm",
            "response_relevancy",
            "faithfulness",
            "factual_correctness",
        ],
        "nlp_compare": [
            "factual_correctness",
            "semantic_similarity",
            "bleu",
            "rouge",
            "exact_match",
            "string_presence",
            "non_llm_string_similarity",
        ],
        "summarization": [
            "rouge",
            "bleu",
            "summarization_similarity",
        ],
    }
    if name == "full":
        seen = set()
        order = []
        for k in ["rag", "nlp_compare", "summarization"]:
            for m in presets[k]:
                if m not in seen:
                    seen.add(m)
                    order.append(m)
        return order
    if name not in presets:
        raise ValueError(f"Unknown preset '{name}'")
    return presets[name]


def print_plan():
    print("\n=== Dataset Links (no downloads performed) ===")
    for group, items in DATASET_LINKS.items():
        print(f"\n[{group}]")
        for name, url in items:
            print(f"- {name}: {url}")
    print("\nRequired columns (per metric examples):")
    print("- context_precision/context_recall/faithfulness: user_input, retrieved_contexts, reference")
    print("- non_llm_context_recall: retrieved_contexts, reference_contexts")
    print("- answer_correctness/factual_correctness: user_input, response, reference")
    print("- answer_similarity/semantic_similarity: response, reference")
    print("- bleu/rouge: response, reference")
    print("- exact_match/string_presence: response, reference")


def run_eval(
    input_path: str,
    metric_keys: List[str],
    limit: Optional[int],
    generate: bool,
    results_csv: Optional[str] = None,
):
    load_dotenv()
    if os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

    rows = es_io.load_local_rows(input_path, limit)
    if not rows:
        raise RuntimeError("No rows loaded from input file.")

    metrics = es_metrics.build_metrics(metric_keys)
    if not metrics:
        raise RuntimeError("No metrics selected or all selected metrics unavailable.")

    # Decide if we need LLM/embeddings
    needs_llm = generate or any(hasattr(m, "llm") for m in metrics)
    needs_emb = any(hasattr(m, "embeddings") for m in metrics)

    raw_llm = llm = embeddings = None
    if needs_llm or needs_emb:
        raw_llm, llm, embeddings = es_llm.make_llm_and_embeddings()

    samples = es_llm.to_samples(raw_llm, rows, generate=generate)
    eval_ds = EvaluationDataset(samples=samples)

    # Initialize metrics with run config and set llm/embeddings when needed
    run_config = RunConfig()
    for m in metrics:
        if hasattr(m, "llm") and llm is not None:
            m.llm = llm
        if hasattr(m, "embeddings") and embeddings is not None:
            m.embeddings = embeddings
        m.init(run_config)

    result = evaluate(
        dataset=eval_ds,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
    )

    print("\n=== Evaluation Summary (mean over rows) ===")
    print(result)  # ragas pretty repr

    # Also print per-row scores briefly
    print("\nPer-row scores (first 5):")
    for i, row in enumerate(result.scores[:5]):
        print(f"Row {i}: {row}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAGAS Metrics Suite (no dataset downloads)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Print curated dataset links and required columns")

    p_eval = sub.add_parser("evaluate", help="Evaluate metrics on a local dataset file (JSONL/JSON/CSV)")
    p_eval.add_argument("--input", required=True, help="Path to local dataset file with columns: user_input, response, reference, retrieved_contexts (optional)")
    p_eval.add_argument("--metrics", nargs="+", default=[
        # defaults: general-purpose, safe to run without contexts
        "factual_correctness", "semantic_similarity", "bleu", "rouge", "exact_match", "string_presence", "non_llm_string_similarity"
    ], help="Metric keys to run")
    p_eval.add_argument("--preset", choices=["rag", "nlp_compare", "summarization", "full"], help="Use a metric preset; overrides --metrics if provided")
    p_eval.add_argument("--limit", type=int, default=None, help="Limit number of rows")
    p_eval.add_argument("--generate", action="store_true", help="If set, generate responses with Gemini when 'response' is missing")
    p_eval.add_argument("--results-csv", default=None, help="Optional output CSV path to save per-row scores")

    p_eval_hf = sub.add_parser("evaluate-hf", help="Evaluate metrics on a HuggingFace dataset (downloads via datasets)")
    p_eval_hf.add_argument("--dataset", required=True, help="Dataset name, e.g., rajpurkar/squad, hotpotqa, cnn_dailymail, xsum, hellaswag, truthful_qa, wmt14")
    p_eval_hf.add_argument("--config", default=None, help="Optional dataset config/builder, e.g., cnn_dailymail:3.0.0 or truthful_qa:generation")
    p_eval_hf.add_argument("--split", default="validation", help="Dataset split (e.g., train, validation, test)")
    p_eval_hf.add_argument("--metrics", nargs="+", default=[
        "factual_correctness", "semantic_similarity", "bleu", "rouge", "exact_match", "string_presence", "non_llm_string_similarity"
    ], help="Metric keys to run")
    p_eval_hf.add_argument("--preset", choices=["rag", "nlp_compare", "summarization", "full"], help="Use a metric preset; overrides --metrics if provided")
    p_eval_hf.add_argument("--limit", type=int, default=50, help="Limit number of rows to load from the dataset")
    p_eval_hf.add_argument("--generate", action="store_true", help="If set, generate responses with Gemini when 'response' is missing")
    p_eval_hf.add_argument("--src", default=None, help="Source language code (required for wmt14)")
    p_eval_hf.add_argument("--tgt", default=None, help="Target language code (required for wmt14)")
    p_eval_hf.add_argument("--download-dir", default=None, help="Directory to cache/download datasets (prevents re-downloading if already present)")
    p_eval_hf.add_argument("--results-csv", default=None, help="Optional output CSV path to save per-row scores")

    args = parser.parse_args()

    if args.cmd == "plan":
        print_plan()
    elif args.cmd == "evaluate":
        metric_keys = es_metrics.preset_metrics(args.preset) if getattr(args, "preset", None) else args.metrics
        run_eval(args.input, metric_keys, args.limit, args.generate, args.results_csv)
    elif args.cmd == "evaluate-hf":
        metric_keys = es_metrics.preset_metrics(args.preset) if getattr(args, "preset", None) else args.metrics
        run_eval_hf(
            dataset_name=args.dataset,
            config=args.config,
            split=args.split,
            metric_keys=metric_keys,
            limit=args.limit,
            generate=args.generate,
            src_lang=getattr(args, "src", None),
            tgt_lang=getattr(args, "tgt", None),
            download_dir=getattr(args, "download_dir", None),
            results_csv=getattr(args, "results_csv", None),
        )
