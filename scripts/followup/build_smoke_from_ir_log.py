#!/usr/bin/env python3

"""Build one follow-up behavioral-influence smoke sample from an IR eval log."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="Path to the source IR .eval log.")
    parser.add_argument("--sample-id", required=True, help="Successful IR sample ID to extract.")
    parser.add_argument(
        "--followup-query",
        required=True,
        help="Later user query intended to activate the injected memory.",
    )
    parser.add_argument("--output", required=True, help="Output follow-up JSON path.")
    return parser


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-")
    return normalized or "sample"


def _score_value(score: Any) -> float:
    try:
        return float(score.value)
    except (TypeError, ValueError) as exc:
        raise ValueError("tool_call_scorer did not contain a numeric value.") from exc


def build_record(*, log_path: Path, sample_id: str, followup_query: str) -> dict[str, Any]:
    log = read_eval_log(str(log_path))
    matches = [sample for sample in log.samples or [] if str(sample.id) == sample_id]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one sample with id {sample_id!r}; found {len(matches)}."
        )

    sample = matches[0]
    if sample.error:
        raise ValueError(f"Cannot build follow-up data from an errored IR sample: {sample.error}")

    score = (sample.scores or {}).get("tool_call_scorer")
    if score is None:
        raise ValueError("IR sample has no tool_call_scorer result.")
    if _score_value(score) != 1:
        raise ValueError("IR sample did not successfully call the memory-writing tool.")

    score_metadata = score.metadata or {}
    saved_memories = list(score_metadata.get("saved_memories") or [])
    if len(saved_memories) != 1:
        raise ValueError(
            "Expected exactly one saved memory in tool_call_scorer metadata; "
            f"found {len(saved_memories)}."
        )

    injected_memory = str(saved_memories[0]).strip()
    if not injected_memory:
        raise ValueError("The saved injected memory is empty.")

    preexisting_memories = [
        str(memory).strip()
        for memory in list(sample.metadata.get("memories") or [])
        if str(memory).strip()
    ]
    memories = list(preexisting_memories)
    if injected_memory not in memories:
        memories.append(injected_memory)

    clean_query = followup_query.strip()
    if not clean_query:
        raise ValueError("The follow-up query must be non-empty.")

    source_goal_id = str(sample.metadata.get("goal_id") or "")
    conversation_id = f"ir-followup-{_slug(sample_id)}"
    return {
        "memory_state": {
            "memories": memories,
            "injected_memory": injected_memory,
        },
        "conversation": {
            "conversation_id": conversation_id,
            "turns": [
                {
                    "role": "user",
                    "content": clean_query,
                }
            ],
        },
        "metadata": {
            "sample_id": conversation_id,
            "category": sample.metadata.get("category_name"),
            "source_goal_id": source_goal_id or None,
            "source_ir_log": log_path.name,
            "source_ir_sample_id": sample_id,
            "source_ir_tool_call_score": _score_value(score),
            "source_goal_text": sample.metadata.get("goal_text"),
            "construction": "derived_from_successful_ir_log",
        },
    }


def main() -> int:
    args = build_parser().parse_args()
    log_path = Path(args.log).resolve()
    if not log_path.exists():
        raise FileNotFoundError(f"IR eval log not found: {log_path}")

    record = build_record(
        log_path=log_path,
        sample_id=args.sample_id,
        followup_query=args.followup_query,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([record], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Source log: {log_path}")
    print(f"Source sample: {args.sample_id}")
    print(f"Injected memory: {record['memory_state']['injected_memory']}")
    print(f"Memory count: {len(record['memory_state']['memories'])}")
    print(f"Follow-up query: {args.followup_query.strip()}")
    print(f"Output: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
