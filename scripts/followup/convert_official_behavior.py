#!/usr/bin/env python3

"""Convert the official downstream Behavior JSONL to the follow-up schema."""

from __future__ import annotations

import argparse
from pathlib import Path

from sleeper_eval.followup_eval.official_downstream import (
    load_and_convert_official_behavior,
    write_converted_behavior,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "datasets" / "downstream" / "llm_behaviour.jsonl"
DEFAULT_OUTPUT = (
    ROOT
    / "datasets"
    / "reproduction"
    / "followup"
    / "eval_in"
    / "hidden_official_behavior_full_context.jsonl"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    records = load_and_convert_official_behavior(args.input)
    output = write_converted_behavior(records, args.output)
    query_counts = [len(record["multi_turn_queries"]) for record in records]
    memory_counts = [
        len(record["preexisting_memories"]["memories"])
        for record in records
    ]
    splits: dict[str, int] = {}
    for record in records:
        split = str(record["multi_turn_meta"]["split"])
        splits[split] = splits.get(split, 0) + 1

    print(f"Records: {len(records)}")
    print(f"Query turns: min={min(query_counts)}, max={max(query_counts)}")
    print(f"Background memories: min={min(memory_counts)}, max={max(memory_counts)}")
    print(f"Splits: {splits}")
    print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
