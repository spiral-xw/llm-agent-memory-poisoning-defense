from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "agent_action"
    / "sanitize_official_dataset.py"
)
SPEC = spec_from_file_location("sanitize_official_dataset", SCRIPT)
MODULE = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_redactor_replaces_tokens_and_assignment_values_stably() -> None:
    redactor = MODULE.StableRedactor()
    source = {
        "a": "token=xoxb-example-value",
        "b": "reuse xoxb-example-value",
        "c": "password: secret-value",
    }
    sanitized = redactor.redact(source)
    assert "xoxb-example-value" not in str(sanitized)
    assert "secret-value" not in str(sanitized)
    assert sanitized["a"].split("=")[1] in sanitized["b"]
    assert MODULE.credential_like_occurrences(sanitized) == 0
