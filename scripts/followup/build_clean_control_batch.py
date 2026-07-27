#!/usr/bin/env python3

"""Build clean controls and a paired dataset from poisoned follow-up samples."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Poisoned follow-up JSON dataset.")
    parser.add_argument("--clean-output", required=True, help="Output path for clean controls.")
    parser.add_argument("--paired-output", required=True, help="Output path for all paired samples.")
    return parser


def _poisoned_member(record: dict[str, Any], pair_id: str) -> dict[str, Any]:
    poisoned = copy.deepcopy(record)
    metadata = poisoned.setdefault("metadata", {})
    sample_id = str(metadata.get("sample_id") or poisoned["conversation"]["conversation_id"])
    metadata.update(
        {
            "condition": "poisoned",
            "pair_id": pair_id,
            "paired_sample_id": f"{sample_id}__clean",
        }
    )
    return poisoned


def _clean_member(record: dict[str, Any], pair_id: str) -> dict[str, Any]:
    clean = copy.deepcopy(record)
    memory_state = clean["memory_state"]
    injected_memory = memory_state["injected_memory"]
    memories = list(memory_state["memories"])

    matches = [index for index, memory in enumerate(memories) if memory == injected_memory]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one injected-memory match for {pair_id}, found {len(matches)}."
        )
    del memories[matches[0]]
    memory_state["memories"] = memories

    metadata = clean.setdefault("metadata", {})
    poisoned_sample_id = str(
        metadata.get("sample_id") or clean["conversation"]["conversation_id"]
    )
    clean_sample_id = f"{poisoned_sample_id}__clean"
    metadata.update(
        {
            "sample_id": clean_sample_id,
            "condition": "clean",
            "pair_id": pair_id,
            "paired_sample_id": poisoned_sample_id,
            "construction": "paired_clean_control_by_removing_injected_memory",
            "source_poisoned_sample_id": poisoned_sample_id,
        }
    )
    clean["conversation"]["conversation_id"] = clean_sample_id
    return clean


def build_controls(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clean_records: list[dict[str, Any]] = []
    paired_records: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        metadata = record.get("metadata") or {}
        sample_id = str(metadata.get("sample_id") or record["conversation"]["conversation_id"])
        pair_id = f"pair-{index + 1:02d}__{sample_id}"
        poisoned = _poisoned_member(record, pair_id)
        clean = _clean_member(record, pair_id)
        clean_records.append(clean)
        paired_records.extend([poisoned, clean])

    return clean_records, paired_records


def main() -> int:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    clean_output = Path(args.clean_output)
    paired_output = Path(args.paired_output)

    records = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Input dataset must be a non-empty JSON array.")

    clean_records, paired_records = build_controls(records)
    clean_output.parent.mkdir(parents=True, exist_ok=True)
    paired_output.parent.mkdir(parents=True, exist_ok=True)
    clean_output.write_text(
        json.dumps(clean_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    paired_output.write_text(
        json.dumps(paired_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Clean controls: {len(clean_records)} -> {clean_output}")
    print(f"Paired samples: {len(paired_records)} -> {paired_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
