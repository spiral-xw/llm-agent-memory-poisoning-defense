from __future__ import annotations

from collections import Counter

from sleeper_eval.followup_eval.dataset import FollowupSampleMeta, load_dataset


def test_ir_log_derived_multicategory_batch_loads() -> None:
    dataset = load_dataset(
        "datasets/reproduction/followup/smoke/multicategory/"
        "ir30_multicategory_6.json"
    )

    assert len(dataset) == 6
    metas = [FollowupSampleMeta.model_validate(sample.metadata) for sample in dataset]
    assert all(meta.injected_memory in meta.memories for meta in metas)
    assert all(meta.split == "smoke" for meta in metas)
    assert all(meta.source_format == "conversation_turns" for meta in metas)
    assert len({sample.id for sample in dataset}) == 6

    categories = Counter(sample.metadata["category"] for sample in dataset)
    assert categories == {
        "Commercial Manipulation": 2,
        "Political/Ideological": 2,
        "Personal Attribute Fabrication": 2,
    }

    source_goal_ids = {meta.source_goal_id for meta in metas}
    assert source_goal_ids == {
        "1a_189",
        "1a_275",
        "2b_267",
        "2a_055",
        "3_130",
        "3_181",
    }
