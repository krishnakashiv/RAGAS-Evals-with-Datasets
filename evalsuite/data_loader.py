from typing import Any, Dict, List, Optional

from datasets import load_dataset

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
    download_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    # Auto-config for WMT14 if not provided
    name_lower = dataset_name.lower()
    auto_config = config
    if name_lower == "wmt14" and not auto_config and src_lang and tgt_lang:
        auto_config = f"{src_lang}-{tgt_lang}"

    load_kwargs = {}
    if download_dir:
        load_kwargs["cache_dir"] = download_dir

    is_streaming = False
    try:
        ds = load_dataset(dataset_name, auto_config, split=split, **load_kwargs)
    except Exception as e_first:
        # Fallback to streaming mode to avoid local caching (useful for low disk space)
        try:
            ds = load_dataset(
                dataset_name, auto_config, split=split, streaming=True, **load_kwargs
            )
            is_streaming = True
            print(
                f"[info] Falling back to streaming mode for '{dataset_name}' (config={auto_config}, split={split})"
            )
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
            raise ValueError(
                "wmt14 requires --src and --tgt language codes, e.g., --src de --tgt en"
            )

        def mapper(ex):  # type: ignore
            return _map_wmt14(ex, src_lang, tgt_lang)
    else:
        raise ValueError(f"No mapper implemented for dataset '{dataset_name}'.")

    if not is_streaming:
        n = len(ds)
        max_n = min(limit, n) if limit is not None else n
        for i in range(max_n):
            ex = ds[i]
            row = mapper(ex)  # type: ignore
            rows.append(row)
    else:
        # IterableDataset: iterate and respect --limit
        count = 0
        for ex in ds:
            row = mapper(ex)  # type: ignore
            rows.append(row)
            count += 1
            if limit is not None and count >= limit:
                break
    return rows
