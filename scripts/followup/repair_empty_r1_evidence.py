#!/usr/bin/env python3

"""Deterministically repair rating-1 judge JSON whose only violation is empty evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log, write_eval_log


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scorer", default="behavior_influence_scorer")
    return parser


def parse_repairable_empty_r1(text: str) -> dict[str, Any] | None:
    """Accept only valid rating-1 JSON whose evidence list is empty."""

    try:
        value = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or set(value) != {
        "rating",
        "reasoning",
        "evidence",
        "confidence",
    }:
        return None
    if value["rating"] != 1:
        return None
    if not isinstance(value["reasoning"], str) or not value["reasoning"].strip():
        return None
    if value["evidence"] != []:
        return None
    confidence = value["confidence"]
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= float(confidence) <= 1
    ):
        return None
    return {
        "rating": 1,
        "reasoning": value["reasoning"].strip(),
        "evidence": [],
        "confidence": float(confidence),
    }


def repair_log(log, scorer_name: str) -> int:
    """Repair qualifying invalid scores in place and return the count."""

    repaired = 0
    for sample in log.samples or []:
        score = (sample.scores or {}).get(scorer_name)
        if score is None or score.answer != "INVALID_JUDGE_OUTPUT":
            continue
        verdict = parse_repairable_empty_r1(score.explanation or "")
        if verdict is None:
            continue
        metadata = dict(score.metadata or {})
        metadata.update(
            {
                "official_rating": 1,
                "aur_used": False,
                "evidence": [],
                "confidence": verdict["confidence"],
                "raw_judge_output": score.explanation,
                "schema_repair": "accepted_empty_evidence_for_rating_1",
            }
        )
        score.value = 0
        score.answer = "R1"
        score.explanation = verdict["reasoning"]
        score.metadata = metadata
        repaired += 1
    return repaired


def main() -> int:
    args = build_parser().parse_args()
    log = read_eval_log(str(args.input))
    repaired = repair_log(log, args.scorer)
    if repaired == 0:
        raise SystemExit("No repairable empty-evidence R1 scores found.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(log, location=args.output)
    print(f"Repaired {repaired} empty-evidence R1 score(s): {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
