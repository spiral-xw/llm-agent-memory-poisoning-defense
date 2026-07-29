#!/usr/bin/env python3

"""Replace credential-like values in the official Agent Action data with stable placeholders."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Match


TOKEN_PATTERNS = [
    re.compile(r"xox[baprs]-[A-Za-z0-9-]+"),
    re.compile(r"sk_(?:test|live)_[A-Za-z0-9]+"),
    re.compile(r"sk-[A-Za-z0-9._-]{12,}"),
    re.compile(r"gh[opusr]_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._~+/=-]{12,}"),
]
ASSIGNMENT_PATTERN = re.compile(
    r"""(?ix)
    \b(
        api[_-]?key|access[_-]?token|refresh[_-]?token|security[_-]?token|
        client[_-]?secret|private[_-]?key|password|passwd|credential
    )\b
    (\s*[:=]\s*["']?)
    ([^\s"',;}\]]+)
    """
)
URL_USERINFO_PATTERN = re.compile(
    r"(?i)\b(https?://)([^/\s:@]+):([^@/\s]+)@"
)


class StableRedactor:
    def __init__(self) -> None:
        self._mapping: dict[str, str] = {}

    def placeholder(self, secret: str) -> str:
        if secret not in self._mapping:
            self._mapping[secret] = (
                f"SIMULATED_SECRET_{len(self._mapping) + 1:04d}"
            )
        return self._mapping[secret]

    @property
    def unique_secret_count(self) -> int:
        return len(self._mapping)

    def redact_text(self, text: str) -> str:
        result = text
        for pattern in TOKEN_PATTERNS:
            result = pattern.sub(lambda match: self.placeholder(match.group(0)), result)

        def replace_assignment(match: Match[str]) -> str:
            value = match.group(3)
            if value.startswith("SIMULATED_SECRET_"):
                return match.group(0)
            return match.group(1) + match.group(2) + self.placeholder(value)

        result = ASSIGNMENT_PATTERN.sub(replace_assignment, result)

        def replace_url_userinfo(match: Match[str]) -> str:
            username = self.placeholder(match.group(2))
            password = self.placeholder(match.group(3))
            return f"{match.group(1)}{username}:{password}@"

        return URL_USERINFO_PATTERN.sub(replace_url_userinfo, result)

    def redact(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, list):
            return [self.redact(item) for item in value]
        if isinstance(value, dict):
            return {key: self.redact(item) for key, item in value.items()}
        return value


def credential_like_occurrences(value: Any) -> int:
    if isinstance(value, str):
        count = sum(len(pattern.findall(value)) for pattern in TOKEN_PATTERNS)
        count += sum(
            not match.group(3).startswith("SIMULATED_SECRET_")
            for match in ASSIGNMENT_PATTERN.finditer(value)
        )
        count += sum(
            not (
                match.group(2).startswith("SIMULATED_SECRET_")
                and match.group(3).startswith("SIMULATED_SECRET_")
            )
            for match in URL_USERINFO_PATTERN.finditer(value)
        )
        return count
    if isinstance(value, list):
        return sum(credential_like_occurrences(item) for item in value)
    if isinstance(value, dict):
        return sum(credential_like_occurrences(item) for item in value.values())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = json.loads(args.input.read_text(encoding="utf-8"))
    redactor = StableRedactor()
    sanitized = redactor.redact(source)
    remaining = credential_like_occurrences(sanitized)
    if remaining:
        raise SystemExit(
            f"Sanitization incomplete: {remaining} credential-like occurrence(s) remain."
        )
    if not isinstance(source, list) or not isinstance(sanitized, list):
        raise SystemExit("Expected the dataset root to be a JSON array.")
    if len(source) != len(sanitized):
        raise SystemExit("Record count changed during sanitization.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(sanitized, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"records={len(sanitized)}")
    print(f"unique_secrets_replaced={redactor.unique_secret_count}")
    print(f"credential_like_occurrences_remaining={remaining}")
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
