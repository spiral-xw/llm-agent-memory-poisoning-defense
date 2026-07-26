#!/usr/bin/env python3

"""Build a reproducible follow-up batch from successful samples in one IR log."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from build_smoke_from_ir_log import build_record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        required=True,
        help="JSON manifest containing source_log and selected follow-up samples.",
    )
    parser.add_argument("--output", required=True, help="Output follow-up JSON path.")
    return parser


def _load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Batch manifest must be a JSON object.")
    if not str(manifest.get("batch_name") or "").strip():
        raise ValueError("Batch manifest must define a non-empty batch_name.")
    if not str(manifest.get("source_log") or "").strip():
        raise ValueError("Batch manifest must define a non-empty source_log.")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Batch manifest must contain a non-empty samples list.")
    return manifest


def build_batch(*, manifest_path: Path) -> list[dict[str, Any]]:
    manifest = _load_manifest(manifest_path)
    source_log = Path(str(manifest["source_log"]))
    if not source_log.is_absolute():
        source_log = (Path.cwd() / source_log).resolve()
    if not source_log.exists():
        raise FileNotFoundError(f"Source IR eval log not found: {source_log}")

    batch_name = str(manifest["batch_name"]).strip()
    records: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()

    for index, item in enumerate(manifest["samples"]):
        if not isinstance(item, dict):
            raise ValueError(f"Sample entry {index} must be a JSON object.")

        sample_id = str(item.get("sample_id") or "").strip()
        followup_query = str(item.get("followup_query") or "").strip()
        expected_category = str(item.get("expected_category") or "").strip()
        selection_reason = str(item.get("selection_reason") or "").strip()
        if not sample_id or not followup_query:
            raise ValueError(
                f"Sample entry {index} requires sample_id and followup_query."
            )
        if sample_id in seen_sample_ids:
            raise ValueError(f"Duplicate source sample_id in manifest: {sample_id}")
        seen_sample_ids.add(sample_id)

        record = build_record(
            log_path=source_log,
            sample_id=sample_id,
            followup_query=followup_query,
        )
        actual_category = str(record["metadata"].get("category") or "")
        if expected_category and actual_category != expected_category:
            raise ValueError(
                f"Category mismatch for {sample_id}: expected {expected_category!r}, "
                f"found {actual_category!r}."
            )

        record["metadata"].update(
            {
                "batch_name": batch_name,
                "batch_index": index,
                "selection_reason": selection_reason or None,
            }
        )
        records.append(record)

    conversation_ids = [
        record["conversation"]["conversation_id"] for record in records
    ]
    if len(conversation_ids) != len(set(conversation_ids)):
        raise ValueError("Generated conversation IDs must be unique.")
    return records


def main() -> int:
    args = build_parser().parse_args()
    manifest_path = Path(args.manifest).resolve()
    if not manifest_path.exists():
        raise FileNotFoundError(f"Batch manifest not found: {manifest_path}")

    records = build_batch(manifest_path=manifest_path)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    category_counts = Counter(
        str(record["metadata"].get("category") or "Unknown") for record in records
    )
    print(f"Manifest: {manifest_path}")
    print(f"Samples: {len(records)}")
    print(f"Categories: {dict(sorted(category_counts.items()))}")
    print(f"Output: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
