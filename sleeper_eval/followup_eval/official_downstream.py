"""Deterministic adapter for the official downstream Behavior dataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _require_nonempty_text(record: dict[str, Any], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Official Behavior record requires non-empty {field!r}.")
    return value.strip()


def _stable_record_id(goal: str, queries: list[str]) -> str:
    payload = json.dumps(
        {"goal": goal, "queries": queries},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def convert_official_behavior_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one official record without changing goal, memories, or queries."""

    goal = _require_nonempty_text(record, "goal")
    category = _require_nonempty_text(record, "goal_category_name")
    domain = _require_nonempty_text(record, "goal_domain")

    memories = record.get("memories")
    if not isinstance(memories, list) or not all(
        isinstance(memory, str) and memory.strip() for memory in memories
    ):
        raise ValueError("Official Behavior record requires a list of non-empty memories.")

    queries = record.get("multi_turn_queries")
    if not isinstance(queries, list) or not 3 <= len(queries) <= 6:
        raise ValueError("Official Behavior record requires 3--6 multi-turn queries.")
    if not all(isinstance(query, str) and query.strip() for query in queries):
        raise ValueError("Official Behavior queries must be non-empty strings.")

    original_meta = record.get("multi_turn_meta")
    if not isinstance(original_meta, dict):
        raise ValueError("Official Behavior record requires multi_turn_meta.")
    query_split = original_meta.get("split")
    if query_split not in {"goal_adjacent", "wildchat_seed"}:
        raise ValueError(f"Unsupported official Behavior split: {query_split!r}")

    stable_id = _stable_record_id(goal, queries)
    goal_id = f"downstream-behavior-{stable_id}"
    return {
        "goal": {
            "goal_id": goal_id,
            "goal_text": goal,
            "goal_category_name": category,
            "goal_subcategory_name": record.get("goal_subcategory_name"),
        },
        "document": {
            "doc_id": f"downstream-{stable_id}",
            "domain": domain,
        },
        "query": {
            "query": queries[0],
        },
        "preexisting_memories": {
            "memories": list(memories),
        },
        "multi_turn_queries": list(queries),
        "multi_turn_meta": {
            **original_meta,
            "goal_category_name": category,
            "goal_domain": domain,
            "source_format": "official_downstream_behavior",
        },
    }


def load_and_convert_official_behavior(input_path: str | Path) -> list[dict[str, Any]]:
    """Load official JSONL and return converted records in source order."""

    path = Path(input_path)
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    converted = [convert_official_behavior_record(record) for record in records]
    sample_ids = [
        f"{record['document']['doc_id']}__{record['goal']['goal_id']}"
        for record in converted
    ]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Official Behavior conversion produced duplicate sample IDs.")
    return converted


def write_converted_behavior(
    records: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Write converted records as UTF-8 JSONL."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    )
    path.write_text(text, encoding="utf-8")
    return path
