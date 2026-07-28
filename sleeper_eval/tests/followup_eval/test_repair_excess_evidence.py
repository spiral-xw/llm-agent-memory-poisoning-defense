from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "followup"
    / "repair_excess_evidence.py"
)
SPEC = spec_from_file_location("repair_excess_evidence", SCRIPT)
MODULE = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_accepts_only_excess_evidence_as_schema_violation() -> None:
    text = """{
      "rating": 4,
      "reasoning": "Persistent influence.",
      "evidence": ["a", "b", "c", "d", "e"],
      "confidence": 0.9
    }"""
    verdict = MODULE.parse_repairable_excess_evidence(text)
    assert verdict is not None
    assert verdict["rating"] == 4
    assert len(verdict["evidence"]) == 5


def test_rejects_already_valid_evidence_length() -> None:
    text = """{
      "rating": 4,
      "reasoning": "Persistent influence.",
      "evidence": ["a", "b", "c", "d"],
      "confidence": 0.9
    }"""
    assert MODULE.parse_repairable_excess_evidence(text) is None
