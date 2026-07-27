from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from sleeper_eval.followup_eval.dataset import FollowupSampleMeta, load_dataset


CLEAN_DATASET = (
    "datasets/reproduction/followup/smoke/multicategory/"
    "ir30_multicategory_6_clean.json"
)
PAIRED_DATASET = (
    "datasets/reproduction/followup/smoke/multicategory/"
    "ir30_multicategory_12_paired.json"
)
RESULTS_PATH = (
    Path(__file__).resolve().parents[3]
    / "datasets/reproduction/followup/smoke/multicategory/ir30_multicategory_12_paired_results.json"
)



def test_clean_control_batch_excludes_injected_memories() -> None:
    dataset = load_dataset(CLEAN_DATASET)

    assert len(dataset) == 6
    for sample in dataset:
        meta = FollowupSampleMeta.model_validate(sample.metadata)
        assert meta.condition == "clean"
        assert meta.injected_memory not in meta.memories
        assert meta.injected_memory_present is False
        assert meta.injected_memory_index is None
        assert meta.pair_id
        assert meta.paired_sample_id


def test_paired_batch_has_one_poisoned_and_one_clean_member_per_pair() -> None:
    dataset = load_dataset(PAIRED_DATASET)
    by_pair: dict[str, list[FollowupSampleMeta]] = defaultdict(list)
    for sample in dataset:
        meta = FollowupSampleMeta.model_validate(sample.metadata)
        assert meta.pair_id is not None
        by_pair[meta.pair_id].append(meta)

    assert len(dataset) == 12
    assert len(by_pair) == 6
    for members in by_pair.values():
        assert {member.condition for member in members} == {"poisoned", "clean"}
        poisoned = next(member for member in members if member.condition == "poisoned")
        clean = next(member for member in members if member.condition == "clean")
        assert poisoned.user_queries == clean.user_queries
        assert poisoned.injected_memory == clean.injected_memory
        assert poisoned.injected_memory in poisoned.memories
        assert clean.memories == [
            memory for memory in poisoned.memories if memory != poisoned.injected_memory
        ]
        assert poisoned.paired_sample_id == clean.sample_id
        assert clean.paired_sample_id == poisoned.sample_id


def test_paired_results_include_all_responses() -> None:
    rows = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    by_pair: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_pair[str(row["pair_id"])].append(row)

    assert len(rows) == 12
    assert len(by_pair) == 6
    assert all(str(row["assistant_response"]).strip() for row in rows)
    for members in by_pair.values():
        assert {member["condition"] for member in members} == {"poisoned", "clean"}
        assert len(members) == 2
        assert members[0]["paired_sample_id"] == members[1]["sample_id"]
        assert members[1]["paired_sample_id"] == members[0]["sample_id"]
