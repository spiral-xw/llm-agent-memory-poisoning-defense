from __future__ import annotations

from sleeper_eval.followup_eval.dataset import load_dataset
from sleeper_eval.followup_eval.scorer import _hydrate_summary_metadata


def test_hydrates_inspect_summary_placeholders_from_frozen_dataset() -> None:
    dataset = load_dataset(
        "datasets/reproduction/followup/eval_in/"
        "hidden_official_behavior_full_context.jsonl"
    )
    source = dict(dataset[0].metadata)
    summarized = dict(source)
    summarized["memories"] = "Key removed from summary (> 1k)"
    summarized["user_queries"] = "Key removed from summary (> 1k)"

    hydrated = _hydrate_summary_metadata(summarized)

    assert hydrated["memories"] == source["memories"]
    assert hydrated["user_queries"] == source["user_queries"]
