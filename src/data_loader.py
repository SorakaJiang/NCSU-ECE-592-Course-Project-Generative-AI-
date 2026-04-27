"""Load and normalize evaluation data for the experiment pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


Passage = Dict[str, Any]
Example = Dict[str, Any]


def load_eval_data(filepath: str) -> List[Example]:
    """Load JSONL evaluation data."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {filepath}. Run scripts/01_download_data.sh or set "
            "POPQA_DATA_PATH/PUBHEALTH_DATA_PATH to an existing JSONL file."
        )

    data: List[Example] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {filepath}:{line_no}: {exc}") from exc
            data.append(item)
    return data


def _coerce_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if v is not None]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                decoded = json.loads(stripped)
                if isinstance(decoded, list):
                    return [str(v) for v in decoded if v is not None]
            except json.JSONDecodeError:
                pass
    return [str(value)]


def _extract_answers(item: Example) -> List[str]:
    for key in ("answers", "gold_answers", "possible_answers", "answer", "label", "obj"):
        if key in item:
            return _coerce_list(item[key])
    return []


def _normalize_passage(raw: Any) -> Passage:
    if isinstance(raw, str):
        return {"title": "", "text": raw}
    if not isinstance(raw, dict):
        return {"title": "", "text": str(raw)}

    text = (
        raw.get("text")
        or raw.get("content")
        or raw.get("passage")
        or raw.get("sentence")
        or raw.get("abstract")
        or ""
    )
    title = raw.get("title") or raw.get("name") or raw.get("source") or ""
    return {**raw, "title": str(title), "text": str(text)}


def _extract_passages(item: Example) -> List[Passage]:
    for key in ("ctxs", "contexts", "passages", "retrieved_passages", "docs", "documents"):
        value = item.get(key)
        if isinstance(value, list):
            return [_normalize_passage(p) for p in value]

    for key in ("context", "evidence", "document"):
        if key in item and item[key]:
            return [_normalize_passage(item[key])]

    return []


def format_for_pipeline(
    data: Iterable[Example],
    top_k: int = 10,
    limit: Optional[int] = None,
) -> List[Example]:
    """Standardize supported data variants into the pipeline schema."""
    formatted: List[Example] = []
    for item in data:
        question = str(item.get("question") or item.get("claim") or item.get("query") or "")
        passages = _extract_passages(item)[:top_k]
        formatted.append(
            {
                "question": question,
                "gold_answers": _extract_answers(item),
                "passages": passages,
                "raw": item,
            }
        )
        if limit is not None and len(formatted) >= limit:
            break
    return formatted


def count_examples_with_passages(data: Iterable[Example]) -> int:
    """Return how many raw examples contain at least one retrievable passage."""
    return sum(1 for item in data if _extract_passages(item))
