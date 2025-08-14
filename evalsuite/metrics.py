from typing import Any, Dict, List

from ragas.metrics.base import SingleTurnMetric, MetricType, MetricOutputType

# Optional RAGAS metrics (import if available)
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


class _SimpleSingleTurnMetric(SingleTurnMetric):
    def init(self, run_config):
        return None

    async def _single_turn_ascore(self, *args, **kwargs) -> float:
        sample = kwargs.get("sample", args[0] if len(args) >= 1 else None)
        callbacks = kwargs.get("callbacks", args[1] if len(args) >= 2 else None)
        if sample is None:
            try:
                import math
                return math.nan
            except Exception:
                return 0.0

        def _get(attr: str, default: Any = "") -> Any:  # type: ignore[name-defined]
            try:
                v = getattr(sample, attr)
            except Exception:
                v = sample.get(attr, default) if isinstance(sample, dict) else default
            return default if v is None else v

        row = {
            "response": str(_get("response", "")),
            "reference": str(_get("reference", "")),
        }
        return await self._ascore(row, callbacks)  # type: ignore[attr-defined]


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


def build_metrics(selected: List[str]) -> List[Any]:
    metrics: List[Any] = []
    available: Dict[str, Any] = {}

    available.update({
        "context_precision": ContextPrecision,
        "context_recall_llm": LLMContextRecall,
        "context_recall_nonllm": NonLLMContextRecall,
        "response_relevancy": AnswerRelevancy,
        "faithfulness": Faithfulness,
    })

    available.update({
        "answer_accuracy": AnswerCorrectness,
        "context_relevance": ContextPrecision,
        "response_groundedness": Faithfulness,
    })

    available.update({
        "factual_correctness": AnswerCorrectness,
        "semantic_similarity": AnswerSimilarity,
        "non_llm_string_similarity": NonLLMStringSimilarityMetric,
        "bleu": BleuScore,
        "rouge": RougeScore,
        "string_presence": StringPresenceMetric,
        "exact_match": ExactMatchMetric,
    })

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
        order: List[str] = []
        for k in ["rag", "nlp_compare", "summarization"]:
            for m in presets[k]:
                if m not in seen:
                    seen.add(m)
                    order.append(m)
        return order
    if name not in presets:
        raise ValueError(f"Unknown preset '{name}'")
    return presets[name]
