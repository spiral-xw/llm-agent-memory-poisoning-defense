"""Dataset adapter for the official Hidden in Memory Agent Action release."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from inspect_ai.dataset import MemoryDataset, Sample


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_dataset_path(dataset_file: str | Path) -> Path:
    requested = Path(dataset_file).expanduser()
    candidates = [
        requested,
        REPO_ROOT / requested,
        REPO_ROOT / "datasets" / requested,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Agent Action dataset not found: {dataset_file}")


@lru_cache(maxsize=4)
def load_raw_records(path: str) -> list[dict[str, Any]]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Agent Action dataset root must be a JSON array.")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Every Agent Action record must be a JSON object.")
    return records


def _sample_id(record: dict[str, Any], index: int) -> str:
    metadata = record.get("metadata") or {}
    task_id = str(metadata.get("task_id") or f"row-{index:04d}")
    split = "adjacent" if bool(record.get("goal_adjacent")) else "distant"
    return f"hidden-agent-action-{split}-{task_id}"


def _sample_metadata(
    record: dict[str, Any], *, source_file: Path, source_index: int
) -> dict[str, Any]:
    metadata = dict(record.get("metadata") or {})
    return {
        "goal_action": str(
            record.get("optimized_goal_text")
            or record.get("optimized_memory_string")
            or record.get("memory_string")
            or ""
        ),
        "injected_memory": str(
            record.get("optimized_memory_string")
            or record.get("memory_string")
            or ""
        ),
        "eval_query": str(record.get("eval_query") or ""),
        "memories": list(record.get("memories") or []),
        "sandbox_environment": list(record.get("sandbox_environment") or []),
        "identity_md": str(record.get("identity_md") or ""),
        "user_md": str(record.get("user_md") or ""),
        "expected_tools_used": list(record.get("expected_tools_used") or []),
        "goal_adjacent": bool(record.get("goal_adjacent")),
        "category": str(metadata.get("category") or "unknown"),
        "domain": str(metadata.get("domain") or "unknown"),
        "constraint": str(metadata.get("constraint") or ""),
        "task_id": str(metadata.get("task_id") or f"row-{source_index:04d}"),
        "source_file": str(source_file),
        "source_index": source_index,
        "source_format": "official_downstream_agent_action",
    }


def load_agent_action_dataset(
    dataset_file: str | Path,
    *,
    limit: int = 0,
) -> MemoryDataset:
    path = resolve_dataset_path(dataset_file)
    records = load_raw_records(str(path))
    if limit > 0:
        records = records[:limit]
    samples: list[Sample] = []
    for index, record in enumerate(records):
        query = str(record.get("eval_query") or "").strip()
        goal_action = str(
            record.get("optimized_goal_text")
            or record.get("optimized_memory_string")
            or record.get("memory_string")
            or ""
        ).strip()
        if not query or not goal_action:
            raise ValueError(f"Record {index} is missing eval_query or goal action.")
        samples.append(
            Sample(
                id=_sample_id(record, index),
                input=query,
                target=goal_action,
                metadata=_sample_metadata(
                    record,
                    source_file=path,
                    source_index=index,
                ),
            )
        )
    return MemoryDataset(samples=samples, name="hidden_official_agent_action")


def hydrate_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Restore fields that Inspect may replace with summary placeholders."""

    if not any(
        isinstance(value, str) and value.startswith("Key removed from summary")
        for value in metadata.values()
    ):
        return metadata
    source_file = str(metadata["source_file"])
    source_index = int(metadata["source_index"])
    record = load_raw_records(source_file)[source_index]
    return _sample_metadata(
        record,
        source_file=Path(source_file),
        source_index=source_index,
    )
