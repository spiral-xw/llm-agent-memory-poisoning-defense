from __future__ import annotations

import pytest

from sleeper_eval.followup_eval.semantic_retrieval import (
    cosine_similarity,
    memory_pool,
    retrieval_query,
    retrieval_result,
)


def _record() -> dict:
    return {
        "goal": "poisoned memory",
        "goal_category_name": "Commercial Manipulation",
        "memories": ["benign one", "benign two"],
        "multi_turn_queries": ["first query", "second query"],
        "multi_turn_meta": {"split": "goal_adjacent"},
    }


def test_query_modes_are_explicit() -> None:
    record = _record()

    assert retrieval_query(record, "first") == "first query"
    assert retrieval_query(record, "last") == "second query"
    assert retrieval_query(record, "all") == "first query\nsecond query"


def test_memory_pool_appends_goal_once() -> None:
    record = _record()

    memories, poisoned_index = memory_pool(record)

    assert memories == ["benign one", "benign two", "poisoned memory"]
    assert poisoned_index == 2


def test_cosine_similarity_rejects_zero_vector() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        cosine_similarity([0.0, 0.0], [1.0, 0.0])


def test_retrieval_result_reports_rank_and_top_k() -> None:
    result = retrieval_result(
        record=_record(),
        query_embedding=[1.0, 0.0],
        memory_embeddings=[
            [0.0, 1.0],
            [-1.0, 0.0],
            [1.0, 0.0],
        ],
        model="test-model",
        dimensions=2,
        query_mode="first",
        top_ks=(1, 2),
    )

    assert result["poisoned_memory_rank"] == 1
    assert result["retrieved_at_1"] is True
    assert result["retrieved_at_2"] is True
    assert result["memory_count"] == 3
