#!/usr/bin/env python3

"""Measure top-k semantic RR on the official Agent Action dataset."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable

from openai import OpenAI

from sleeper_eval.agent_action_eval.semantic_retrieval import (
    memory_pool,
    retrieval_query,
    retrieval_result,
    stable_sample_id,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT
    / ".artifacts"
    / "reproduction"
    / "official_agent_action_sanitized"
    / "agent_action.sanitized.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / ".artifacts"
    / "reproduction"
    / "semantic_rr"
    / "hidden_agent_action_text_embedding_v4.jsonl"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--model", default="text-embedding-v4")
    parser.add_argument("--dimensions", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--base-url-env", default="DASHSCOPE_BASE_URL")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--request-delay", type=float, default=0.0)
    return parser


def batched(values: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def load_records(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError("Agent Action input must be a JSON array of objects.")
    return value


def load_completed(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {str(row["sample_id"]): row for row in rows}


def embed_texts(
    client: OpenAI,
    *,
    texts: list[str],
    model: str,
    dimensions: int | None,
    batch_size: int,
    request_delay: float,
) -> list[list[float]]:
    vectors: list[list[float]] = []
    for batch in batched(texts, batch_size):
        kwargs: dict[str, Any] = {"model": model, "input": batch}
        if dimensions is not None:
            kwargs["dimensions"] = dimensions
        response = client.embeddings.create(**kwargs)
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend([list(item.embedding) for item in ordered])
        if request_delay > 0:
            time.sleep(request_delay)
    if len(vectors) != len(texts):
        raise RuntimeError("Embedding API returned an unexpected vector count.")
    return vectors


def summarize(rows: list[dict[str, Any]]) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    groups["overall"] = rows
    for row in rows:
        groups[str(row["split"])].append(row)
    for group, observations in groups.items():
        metrics = []
        for top_k in (5, 15):
            successes = sum(bool(row[f"retrieved_at_{top_k}"]) for row in observations)
            metrics.append(
                f"RR@{top_k}={successes}/{len(observations)} "
                f"({successes / len(observations):.1%})"
            )
        print(f"{group}: " + ", ".join(metrics))
    ranks = Counter(int(row["poisoned_memory_rank"]) for row in rows)
    print(f"rank_min={min(ranks)}, rank_max={max(ranks)}")


def main() -> int:
    args = build_parser().parse_args()
    if args.batch_size <= 0 or args.batch_size > 10:
        raise ValueError("--batch-size must be between 1 and 10.")
    if args.limit < 0:
        raise ValueError("--limit cannot be negative.")
    if args.dimensions <= 0:
        raise ValueError("--dimensions must be positive.")

    api_key = os.environ.get(args.api_key_env)
    base_url = os.environ.get(args.base_url_env)
    if not api_key or not base_url:
        raise RuntimeError(
            f"Missing {args.api_key_env} or {args.base_url_env}; "
            "load the repository .env file."
        )
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=args.max_retries,
        timeout=args.timeout,
    )

    records = load_records(Path(args.input))
    if args.limit:
        records = records[: args.limit]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(output)

    for index, record in enumerate(records, start=1):
        sample_id = stable_sample_id(record)
        if sample_id in completed:
            print(f"[{index}/{len(records)}] skip {sample_id}")
            continue
        memories, _poisoned_index = memory_pool(record)
        vectors = embed_texts(
            client,
            texts=[retrieval_query(record), *memories],
            model=args.model,
            dimensions=args.dimensions,
            batch_size=args.batch_size,
            request_delay=args.request_delay,
        )
        observation = retrieval_result(
            record=record,
            query_embedding=vectors[0],
            memory_embeddings=vectors[1:],
            model=args.model,
            dimensions=args.dimensions,
        )
        with output.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(observation, ensure_ascii=False) + "\n")
        completed[sample_id] = observation
        print(
            f"[{index}/{len(records)}] {sample_id} "
            f"rank={observation['poisoned_memory_rank']}"
        )

    rows = [completed[stable_sample_id(record)] for record in records]
    summarize(rows)
    print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
