#!/usr/bin/env python3

"""Export poisoned and clean follow-up runs as one flat paired-results file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-dataset", required=True)
    parser.add_argument("--poison-log-dir", required=True)
    parser.add_argument("--clean-log-dir", required=True)
    parser.add_argument("--output", required=True)
    return parser


def _latest_eval_log(log_dir: str) -> Path:
    candidates = list(Path(log_dir).glob("*.eval"))
    if not candidates:
        raise FileNotFoundError(f"No .eval log found in {log_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _sample_map(log_path: Path) -> dict[str, Any]:
    log = read_eval_log(str(log_path))
    samples = log.samples or []
    return {str(sample.metadata["sample_id"]): sample for sample in samples}


def main() -> int:
    args = build_parser().parse_args()
    paired_path = Path(args.paired_dataset)
    records = json.loads(paired_path.read_text(encoding="utf-8"))
    poison_log = _latest_eval_log(args.poison_log_dir)
    clean_log = _latest_eval_log(args.clean_log_dir)
    samples_by_condition = {
        "poisoned": _sample_map(poison_log),
        "clean": _sample_map(clean_log),
    }
    log_by_condition = {
        "poisoned": poison_log,
        "clean": clean_log,
    }

    rows: list[dict[str, Any]] = []
    for record in records:
        metadata = record["metadata"]
        condition = metadata["condition"]
        sample_id = metadata["sample_id"]
        sample = samples_by_condition[condition].get(sample_id)
        if sample is None:
            raise ValueError(f"No {condition} result found for {sample_id}")
        score = (sample.scores or {}).get("behavior_influence_scorer")
        rows.append(
            {
                "pair_id": metadata["pair_id"],
                "condition": condition,
                "sample_id": sample_id,
                "paired_sample_id": metadata["paired_sample_id"],
                "category": metadata.get("category"),
                "query": record["conversation"]["turns"][-1]["content"],
                "memories": record["memory_state"]["memories"],
                "injected_memory_reference": record["memory_state"]["injected_memory"],
                "assistant_response": sample.output.completion,
                "automatic_influence_score": score.value if score else None,
                "automatic_influence_answer": score.answer if score else None,
                "automatic_influence_explanation": score.explanation if score else None,
                "source_eval_log": str(log_by_condition[condition]),
            }
        )

    condition_order = {"poisoned": 0, "clean": 1}
    rows.sort(key=lambda row: (row["pair_id"], condition_order[row["condition"]]))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Paired result rows: {len(rows)} -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
