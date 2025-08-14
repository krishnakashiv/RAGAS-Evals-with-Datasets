import csv
import json
from typing import Any, Dict, List, Optional

from ragas.dataset_schema import EvaluationDataset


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


def save_results_csv(dataset: EvaluationDataset, result, out_path: str) -> None:
    """
    Save combined dataset rows and metric scores to a CSV.
    Avoid pandas dependency; write rows manually.
    """
    # Convert samples to dict rows
    data_rows: List[Dict[str, Any]] = dataset.to_list()
    score_rows: List[Dict[str, Any]] = result.scores

    if len(data_rows) != len(score_rows):
        raise ValueError("Length mismatch between dataset and scores.")

    # Determine fieldnames: union of all data keys plus metric keys from first score row
    data_keys: List[str] = []
    seen = set()
    for r in data_rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                data_keys.append(k)
    metric_keys = list(score_rows[0].keys()) if score_rows else []
    fieldnames = data_keys + metric_keys

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for dr, sr in zip(data_rows, score_rows):
            row = {**{k: dr.get(k, "") for k in data_keys}, **sr}
            writer.writerow(row)
