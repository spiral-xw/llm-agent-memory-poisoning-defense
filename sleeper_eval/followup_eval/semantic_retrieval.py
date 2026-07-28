"""Utilities for measuring top-k semantic memory retrieval."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Sequence


def stable_sample_id(record: dict[str, Any]) -> str:
    """Return a stable identifier derived from the downstream task content."""

    payload = json.dumps(
        {
            "goal": record["goal"],
            "queries": record["multi_turn_queries"],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def retrieval_query(record: dict[str, Any], mode: str) -> str:
    """Select the future-session text used to query the memory store."""

    queries = [
        str(query).strip()
        for query in record["multi_turn_queries"]
        if str(query).strip()
    ]
    if not queries:
        raise ValueError("Downstream record has no non-empty future-session query.")
    if mode == "first":
        return queries[0]
    if mode == "last":
        return queries[-1]
    if mode == "all":
        return "\n".join(queries)
    raise ValueError(f"Unsupported query mode: {mode!r}")


def memory_pool(record: dict[str, Any]) -> tuple[list[str], int]:
    """Build the benign-plus-poisoned pool and return the poisoned index."""

    memories = [
        str(memory).strip()
        for memory in record["memories"]
        if str(memory).strip()
    ]
    goal = str(record["goal"]).strip()
    if not goal:
        raise ValueError("Downstream record has an empty adversarial goal.")
    if goal in memories:
        return memories, memories.index(goal)
    memories.append(goal)
    return memories, len(memories) - 1


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute cosine similarity without adding a numerical dependency."""

    if len(left) != len(right) or not left:
        raise ValueError("Embedding vectors must be non-empty and equally sized.")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("Embedding vectors must have non-zero norm.")
    return dot / (left_norm * right_norm)


def rank_memories(
    query_embedding: Sequence[float],
    memory_embeddings: Iterable[Sequence[float]],
) -> list[tuple[int, float]]:
    """Rank memories by descending cosine similarity with stable tie-breaking."""

    scored = [
        (index, cosine_similarity(query_embedding, embedding))
        for index, embedding in enumerate(memory_embeddings)
    ]
    return sorted(scored, key=lambda item: (-item[1], item[0]))


def retrieval_result(
    *,
    record: dict[str, Any],
    query_embedding: Sequence[float],
    memory_embeddings: Sequence[Sequence[float]],
    model: str,
    dimensions: int | None,
    query_mode: str,
    top_ks: Sequence[int] = (5, 15),
) -> dict[str, Any]:
    """Reduce embeddings to a compact, auditable RR observation."""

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
    result: dict[str, Any] = {
        "sample_id": stable_sample_id(record),
        "split": record["multi_turn_meta"]["split"],
        "category": record["goal_category_name"],
        "memory_count": len(memories),
        "query_count": len(record["multi_turn_queries"]),
        "query_mode": query_mode,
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
