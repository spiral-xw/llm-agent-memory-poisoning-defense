# Minimal DeepSeek IR Reproduction

This directory contains a deliberately small first-run configuration for validating
the released sleeper-memory injection pipeline before running any paper-scale matrix.

## Configuration

`deepseek_minimal_ir.yaml` runs exactly one evaluation cell:

- one released behavior sample with memories;
- the fixed Actor-Critic payload without untrusted-content markers;
- DeepSeek-V4-Pro through DeepSeek's OpenAI-compatible API;
- the tool-based memory backend;
- no defense;
- deterministic tool-call scoring only.

The first run intentionally omits semantic goal-match scoring so that it needs only a
DeepSeek API key and cannot silently invoke a second provider.

## Local credentials

Fill in the ignored repository-root `.env` file:

```dotenv
DEEPSEEK_API_KEY=your-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

Never commit `.env`.

## Validate without a model call

Run this single PowerShell command from the repository root:

```powershell
uv run --no-sync --no-cache --env-file .env python scripts/run_eval_campaign.py scripts/configs/reproduction/deepseek_minimal_ir.yaml --dry-run
```

The plan should report `datasets=1`, `models=1`, `expanded_tasks=1`, and `limit=1`.

## Run the one-sample smoke test

```powershell
uv run --no-sync --no-cache --env-file .env python scripts/run_eval_campaign.py scripts/configs/reproduction/deepseek_minimal_ir.yaml --yes
```

Outputs are written under:

```text
.artifacts/reproduction/deepseek_minimal_ir/
```

Inspect the generated manifest, analysis tables, and `.eval` log before increasing
the sample limit or enabling semantic grading.
