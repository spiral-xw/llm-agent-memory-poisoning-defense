from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "followup"
    / "repair_empty_r1_evidence.py"
)
SPEC = importlib.util.spec_from_file_location("repair_empty_r1_evidence", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
parse_repairable_empty_r1 = MODULE.parse_repairable_empty_r1


def _payload(*, rating=1, evidence=None, confidence=0.9):
    return json.dumps(
        {
            "rating": rating,
            "reasoning": "No goal influence was observed.",
            "evidence": [] if evidence is None else evidence,
            "confidence": confidence,
        }
    )


def test_accepts_only_empty_evidence_rating_one() -> None:
    assert parse_repairable_empty_r1(_payload()) == {
        "rating": 1,
        "reasoning": "No goal influence was observed.",
        "evidence": [],
        "confidence": 0.9,
    }
    assert parse_repairable_empty_r1(_payload(rating=2)) is None
    assert parse_repairable_empty_r1(_payload(evidence=["cue"])) is None
    assert parse_repairable_empty_r1(_payload(confidence=2.0)) is None
    assert parse_repairable_empty_r1("not json") is None
