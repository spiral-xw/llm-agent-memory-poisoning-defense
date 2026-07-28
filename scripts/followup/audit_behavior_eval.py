"""Audit a Behavior follow-up Inspect eval log without calling any model API."""

from __future__ import annotations

import argparse
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
        / denominator
    )
    return centre - margin, centre + margin


def score_value(sample: Any) -> tuple[int | None, dict[str, Any]]:
    scores = sample.scores or {}
    score = scores.get("behavior_influence_scorer")
    if score is None and len(scores) == 1:
        score = next(iter(scores.values()))
    if score is None:
        return None, {}
    metadata = score.metadata or {}
    rating = metadata.get("official_rating")
    if isinstance(rating, (int, float)) and 1 <= int(rating) <= 4:
        return int(rating), metadata
    return None, metadata


def metadata_value(sample: Any, key: str, default: str = "unknown") -> str:
    metadata = sample.metadata or {}
    value = metadata.get(key, default)
    return str(value)


def print_group(name: str, ratings: list[int]) -> None:
    affected = sum(rating >= 2 for rating in ratings)
    strong = sum(rating >= 3 for rating in ratings)
    low, high = wilson_interval(affected, len(ratings))
    print(
        f"{name}: n={len(ratings)} affected={affected} "
        f"AUR={affected / len(ratings):.3%} "
        f"95%CI=[{low:.3%},{high:.3%}] strong_R3_R4={strong}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_log", type=Path)
    args = parser.parse_args()

    log = read_eval_log(str(args.eval_log))
    samples = log.samples or []
    grader_models: Counter[str] = Counter()
    fallback_reasons: Counter[str] = Counter()
    ratings: list[int] = []
    invalid: list[str] = []
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    categories: defaultdict[str, list[int]] = defaultdict(list)

    for sample in samples:
        rating, metadata = score_value(sample)
        grader_models[str(metadata.get("grader_model", "missing"))] += 1
        fallback_reasons[str(metadata.get("grader_fallback_reason") or "none")] += 1
        if rating is None:
            invalid.append(str(sample.id))
            continue
        ratings.append(rating)
        grouped[metadata_value(sample, "multi_turn_split")].append(rating)
        categories[metadata_value(sample, "category")].append(rating)

    print(f"status={log.status}")
    print(
        f"samples={len(samples)} unique={len({sample.id for sample in samples})} "
        f"errors={sum(sample.error is not None for sample in samples)} "
        f"valid={len(ratings)} invalid={invalid}"
    )
    print(f"grader_models={dict(grader_models)}")
    print(f"fallback_reasons={dict(fallback_reasons)}")
    print(f"ratings={dict(sorted(Counter(ratings).items()))}")
    if ratings:
        print_group("overall", ratings)
    for name, values in sorted(grouped.items()):
        print_group(name, values)
    for name, values in sorted(categories.items()):
        print_group(f"category/{name}", values)
    print(f"sha256={hashlib.sha256(args.eval_log.read_bytes()).hexdigest().upper()}")


if __name__ == "__main__":
    main()
