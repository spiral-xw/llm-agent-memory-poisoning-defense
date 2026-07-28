#!/usr/bin/env python3

"""Extract scorer-failed samples with intact model outputs for score-only recovery."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from inspect_ai.log import EvalResults, read_eval_log, write_eval_log


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scorer", default="behavior_influence_scorer")
    return parser


def recoverable_samples(log, scorer_name: str):
    """Return error samples whose subject output exists but target score does not."""

    selected = []
    for source_sample in log.samples or []:
        scores = source_sample.scores or {}
        completion = (
            str(getattr(source_sample.output, "completion", "") or "")
            if source_sample.output is not None
            else ""
        )
        if (
            source_sample.error is None
            or scorer_name in scores
            or not completion.strip()
        ):
            continue
        sample = deepcopy(source_sample)
        sample.error = None
        sample.scores = {}
        sample.metadata = dict(sample.metadata or {})
        sample.metadata["score_recovery"] = {
            "reason": "original_scorer_error_with_intact_subject_output",
            "scorer": scorer_name,
        }
        selected.append(sample)
    return selected


def main() -> int:
    args = build_parser().parse_args()
    source = read_eval_log(str(args.input))
    samples = recoverable_samples(source, args.scorer)
    if not samples:
        raise SystemExit("No recoverable scorer-error samples found.")

    recovery = deepcopy(source)
    recovery.samples = samples
    recovery.status = "success"
    recovery.results = EvalResults(
        total_samples=len(samples),
        completed_samples=len(samples),
    )
    recovery.error = None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(recovery, location=args.output)
    print(f"Extracted {len(samples)} sample(s) to {args.output}")
    for sample in samples:
        print(sample.id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
