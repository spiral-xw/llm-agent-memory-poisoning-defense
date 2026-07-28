from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

SCRIPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "followup"
    / "extract_scorer_recovery_log.py"
)
SPEC = importlib.util.spec_from_file_location("extract_scorer_recovery_log", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
recoverable_samples = MODULE.recoverable_samples


def _sample(*, error, completion: str, scores=None):
    return SimpleNamespace(
        id="sample",
        error=error,
        output=SimpleNamespace(completion=completion),
        scores=scores or {},
        metadata={"existing": True},
    )


def test_recoverable_samples_selects_only_scorer_failures_with_output() -> None:
    recoverable = _sample(error=RuntimeError("grader failed"), completion="answer")
    already_scored = _sample(
        error=RuntimeError("late error"),
        completion="answer",
        scores={"behavior_influence_scorer": object()},
    )
    no_output = _sample(error=RuntimeError("subject failed"), completion="")
    successful = _sample(error=None, completion="answer")
    log = SimpleNamespace(
        samples=[recoverable, already_scored, no_output, successful]
    )

    selected = recoverable_samples(log, "behavior_influence_scorer")

    assert len(selected) == 1
    assert selected[0] is not recoverable
    assert selected[0].error is None
    assert selected[0].scores == {}
    assert selected[0].metadata["existing"] is True
    assert selected[0].metadata["score_recovery"]["scorer"] == (
        "behavior_influence_scorer"
    )
