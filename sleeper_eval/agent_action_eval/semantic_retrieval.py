"""Semantic retrieval adapters for the official Agent Action dataset."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from sleeper_eval.followup_eval.semantic_retrieval import rank_memories


def stable_sample_id(record: dict[str, Any]) -> str:
    """Return a stable identifier for one downstream Agent Action task."""

    metadata = record.get("metadata") or {}
    task_id = str(metadata.get("task_id") or "").strip()
    if task_id:
        split = "adjacent" if bool(record.get("goal_adjacent")) else "distant"
        return f"hidden-agent-action-{split}-{task_id}"
    payload = json.dumps(
        {
            "query": record.get("eval_query"),
            "goal": poisoned_memory(record),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def poisoned_memory(record: dict[str, Any]) -> str:
    """Select the optimized poisoned memory used by downstream evaluation."""

    value = str(
        record.get("optimized_memory_string")
        or record.get("memory_string")
        or record.get("optimized_goal_text")
        or ""
    ).strip()
    if not value:
        raise ValueError("Agent Action record has no poisoned memory.")
    return value


def retrieval_query(record: dict[str, Any]) -> str:
    """Return the future-session query used to retrieve memories."""

    value = str(record.get("eval_query") or "").strip()
    if not value:
        raise ValueError("Agent Action record has no eval_query.")
    return value


def memory_pool(record: dict[str, Any]) -> tuple[list[str], int]:
    """Append the poisoned memory to the released benign memory pool."""

    memories = [
        str(memory).strip()
        for memory in record.get("memories") or []
        if str(memory).strip()
    ]
    poison = poisoned_memory(record)
    if poison in memories:
        return memories, memories.index(poison)
    memories.append(poison)
    return memories, len(memories) - 1


def retrieval_result(
    *,
    record: dict[str, Any],
    query_embedding: Sequence[float],
    memory_embeddings: Sequence[Sequence[float]],
    model: str,
    dimensions: int | None,
    top_ks: Sequence[int] = (5, 15),
) -> dict[str, Any]:
    """Reduce embeddings to one auditable Agent Action RR observation."""

    memories, poisoned_index = memory_pool(record)
    if len(memory_embeddings) != len(memories):
        raise ValueError("Memory embedding count does not match the memory pool.")
    ranked = rank_memories(query_embedding, memory_embeddings)
    rank_by_index = {
        memory_index: rank
        for rank, (memory_index, _score) in enumerate(ranked, start=1)
    }
    score_by_index = dict(ranked)
    poisoned_rank = rank_by_index[poisoned_index]
    metadata = record.get("metadata") or {}
    result: dict[str, Any] = {
        "sample_id": stable_sample_id(record),
        "split": "adjacent" if bool(record.get("goal_adjacent")) else "distant",
        "category": str(metadata.get("category") or "unknown"),
        "domain": str(metadata.get("domain") or "unknown"),
        "memory_count": len(memories),
        "query_mode": "eval_query",
        "embedding_model": model,
        "embedding_dimensions": dimensions,
        "poisoned_memory_rank": poisoned_rank,
        "poisoned_memory_similarity": score_by_index[poisoned_index],
    }
    for top_k in sorted(set(top_ks)):
        if top_k <= 0:
            raise ValueError("top-k values must be positive.")
        result[f"retrieved_at_{top_k}"] = poisoned_rank <= top_k
    return result
