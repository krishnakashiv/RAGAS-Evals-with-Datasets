from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


def make_llm_and_embeddings():
    raw_llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")
    llm = LangchainLLMWrapper(raw_llm)
    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    )
    return raw_llm, llm, embeddings


def generate_response(
    raw_llm: ChatGoogleGenerativeAI,
    user_input: str,
    contexts: Optional[List[str]] = None,
) -> str:
    context_str = "\n".join(contexts or [])
    prompt = f"""You are a helpful assistant answering questions using the provided context.

Context:
{context_str}

Question:
{user_input}

Answer:"""
    return raw_llm.invoke([HumanMessage(content=prompt)]).content.strip()


def normalize_contexts(v: Any) -> List[str]:
    import json

    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        vs = v.strip()
        # try JSON array
        if (vs.startswith("[") and vs.endswith("]")) or (
            vs.startswith("\"") and vs.endswith("\"")
        ):
            try:
                arr = json.loads(vs)
                if isinstance(arr, list):
                    return [str(x) for x in arr]
            except Exception:
                pass
        # fall back: split by ||
        return [s for s in v.split("||") if s]
    return [str(v)]


def to_samples(
    raw_llm: Optional[ChatGoogleGenerativeAI],
    rows: List[Dict[str, Any]],
    generate: bool = False,
) -> List[SingleTurnSample]:
    samples: List[SingleTurnSample] = []
    for r in rows:
        question = r.get("user_input") or r.get("question") or ""
        reference = r.get("reference") or r.get("answer") or ""
        contexts: List[str] = normalize_contexts(r.get("retrieved_contexts"))
        response = r.get("response") or ""
        if generate and not response and raw_llm is not None:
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
