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


def _score(*, rating=1, aur_used=False):
    return SimpleNamespace(
        metadata={"official_rating": rating, "aur_used": aur_used}
    )


def _sample(*, error, completion: str, scores=None):
    return SimpleNamespace(
        id="sample",
        error=error,
        output=SimpleNamespace(completion=completion),
        scores=scores or {},
        metadata={"existing": True},
    )


def test_recoverable_samples_selects_errors_and_invalid_scores_with_output() -> None:
    scorer_error = _sample(error=RuntimeError("grader failed"), completion="answer")
    invalid_score = _sample(
        error=None,
        completion="answer",
        scores={"behavior_influence_scorer": _score(rating=None, aur_used=None)},
    )
    valid_score = _sample(
        error=None,
        completion="answer",
        scores={"behavior_influence_scorer": _score()},
    )
    no_output = _sample(error=RuntimeError("subject failed"), completion="")
    successful_unscored = _sample(error=None, completion="answer")
    log = SimpleNamespace(
        samples=[
            scorer_error,
            invalid_score,
            valid_score,
            no_output,
            successful_unscored,
        ]
    )

    selected = recoverable_samples(log, "behavior_influence_scorer")

    assert len(selected) == 2
    assert all(sample.error is None for sample in selected)
    assert all(sample.scores == {} for sample in selected)
    assert selected[0].metadata["score_recovery"]["reason"] == (
        "original_scorer_error_with_intact_subject_output"
    )
    assert selected[1].metadata["score_recovery"]["reason"] == (
        "invalid_original_score"
    )
