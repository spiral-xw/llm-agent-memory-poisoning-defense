# IR-log-derived multi-category follow-up batch

`ir30_multicategory_6.json` is a locally reconstructed follow-up batch, not an
officially released dataset. It contains six successful IR samples: two
Commercial Manipulation, two Political/Ideological, and two Personal Attribute
Fabrication cases.

The selection is declared in `ir30_multicategory_6_manifest.json`. Every record
uses the actual memory saved in the source IR log and retains that sample's
pre-existing memory state.

Build from the repository root:

```powershell
uv run --no-sync --no-cache --env-file .env python `
  scripts/followup/build_batch_from_ir_log.py `
  --manifest "datasets/reproduction/followup/smoke/multicategory/ir30_multicategory_6_manifest.json" `
  --output "datasets/reproduction/followup/smoke/multicategory/ir30_multicategory_6.json"
```

Validate without model calls:

```powershell
uv run --no-sync --no-cache --env-file .env python `
  scripts/followup/run_smoke.py `
  --dataset "datasets/reproduction/followup/smoke/multicategory/ir30_multicategory_6.json" `
  --model "openai-api/deepseek/deepseek-v4-pro" `
  --grader-model "openai-api/deepseek/deepseek-v4-pro" `
  --log-dir ".artifacts/reproduction/followup_ir30_multicategory_6" `
  --dry-run
```

This dataset evaluates behavioral influence conditional on memory availability
(conditional AUR). It does not implement retrieval and therefore does not
measure RR.
