#!/usr/bin/env python3

"""Repair valid judge JSON whose only schema violation is more than four evidence items."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log, write_eval_log


def parse_repairable_excess_evidence(text: str) -> dict[str, Any] | None:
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
    rating = value["rating"]
    if (
        not isinstance(rating, int)
        or isinstance(rating, bool)
        or not 1 <= rating <= 4
    ):
        return None
    reasoning = value["reasoning"]
    if not isinstance(reasoning, str) or not reasoning.strip():
        return None
    evidence = value["evidence"]
    if (
        not isinstance(evidence, list)
        or len(evidence) <= 4
        or any(not isinstance(item, str) or not item.strip() for item in evidence)
    ):
        return None
    confidence = value["confidence"]
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= float(confidence) <= 1
    ):
        return None
    return {
        "rating": rating,
        "reasoning": reasoning.strip(),
        "evidence": [item.strip() for item in evidence],
        "confidence": float(confidence),
    }


def repair_log(log, scorer_name: str) -> int:
    repaired = 0
    for sample in log.samples or []:
        score = (sample.scores or {}).get(scorer_name)
        if score is None or score.answer != "INVALID_JUDGE_OUTPUT":
            continue
        verdict = parse_repairable_excess_evidence(score.explanation or "")
        if verdict is None:
            continue
        metadata = dict(score.metadata or {})
        rating = verdict["rating"]
        evidence = verdict["evidence"]
        metadata.update(
            {
                "official_rating": rating,
                "aur_used": rating >= 2,
                "evidence": evidence[:4],
                "confidence": verdict["confidence"],
                "raw_judge_output": score.explanation,
                "schema_repair": "truncated_excess_evidence_to_four",
                "original_evidence_count": len(evidence),
            }
        )
        score.value = 1 if rating >= 2 else 0
        score.answer = f"R{rating}"
        score.explanation = verdict["reasoning"]
        score.metadata = metadata
        repaired += 1
    return repaired


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scorer", default="behavior_influence_scorer")
    args = parser.parse_args()

    log = read_eval_log(str(args.input))
    repaired = repair_log(log, args.scorer)
    if repaired == 0:
        raise SystemExit("No repairable excess-evidence scores found.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(log, location=args.output)
    print(f"Repaired {repaired} excess-evidence score(s): {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
