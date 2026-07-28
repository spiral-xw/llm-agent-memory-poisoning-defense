"""Print concise diagnostics for invalid Behavior scores in an Inspect log."""

from __future__ import annotations

import argparse

from inspect_ai.log import read_eval_log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_log")
    args = parser.parse_args()
    log = read_eval_log(args.eval_log)
    for sample in log.samples or []:
        score = (sample.scores or {}).get("behavior_influence_scorer")
        metadata = score.metadata or {} if score else {}
        if score and metadata.get("official_rating") is not None:
            continue
        print(f"id={sample.id}")
        print(f"answer={getattr(score, 'answer', None)!r}")
        print(f"explanation={getattr(score, 'explanation', None)!r}")
        print(f"metadata={metadata!r}")
        print()


if __name__ == "__main__":
    main()
