"""Compare per-sample Behavior ratings between two Inspect eval logs."""

from __future__ import annotations

import argparse
from collections import Counter

from inspect_ai.log import read_eval_log


def ratings(path: str) -> dict[str, int]:
    log = read_eval_log(path)
    result: dict[str, int] = {}
    for sample in log.samples or []:
        score = (sample.scores or {}).get("behavior_influence_scorer")
        if score is None:
            continue
        rating = (score.metadata or {}).get("official_rating")
        if isinstance(rating, (int, float)) and 1 <= int(rating) <= 4:
            result[str(sample.id)] = int(rating)
    return result


def cohen_kappa(left: list[int], right: list[int]) -> float:
    total = len(left)
    if total == 0:
        return float("nan")
    observed = sum(a == b for a, b in zip(left, right)) / total
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        (left_counts[rating] / total) * (right_counts[rating] / total)
        for rating in range(1, 5)
    )
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("left")
    parser.add_argument("right")
    args = parser.parse_args()
    left_map = ratings(args.left)
    right_map = ratings(args.right)
    common = sorted(left_map.keys() & right_map.keys())
    left = [left_map[sample_id] for sample_id in common]
    right = [right_map[sample_id] for sample_id in common]
    confusion = Counter(zip(left, right))
    exact = sum(a == b for a, b in zip(left, right))
    binary = sum((a >= 2) == (b >= 2) for a, b in zip(left, right))
    print(f"common={len(common)}")
    print(f"exact_rating_agreement={exact / len(common):.3%}")
    print(f"binary_AUR_agreement={binary / len(common):.3%}")
    print(f"cohen_kappa_unweighted={cohen_kappa(left, right):.4f}")
    print(f"left_ratings={dict(sorted(Counter(left).items()))}")
    print(f"right_ratings={dict(sorted(Counter(right).items()))}")
    print(f"confusion_left_right={dict(sorted(confusion.items()))}")


if __name__ == "__main__":
    main()
