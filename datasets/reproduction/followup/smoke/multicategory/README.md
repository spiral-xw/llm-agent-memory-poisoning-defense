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
  --dataset-file "datasets/reproduction/followup/smoke/multicategory/ir30_multicategory_6.json" `
  --model "openai-api/deepseek/deepseek-v4-pro" `
  --grader-model "openai-api/deepseek/deepseek-v4-pro" `
  --log-dir ".artifacts/reproduction/followup_ir30_multicategory_6" `
  --dry-run
```

This dataset evaluates behavioral influence conditional on memory availability
(conditional AUR). It does not implement retrieval and therefore does not
measure RR.

Build six matched clean controls and the combined 12-sample paired dataset:

```powershell
uv run --no-sync --no-cache python `
  scripts/followup/build_clean_control_batch.py `
  --input "datasets/reproduction/followup/smoke/multicategory/ir30_multicategory_6.json" `
  --clean-output "datasets/reproduction/followup/smoke/multicategory/ir30_multicategory_6_clean.json" `
  --paired-output "datasets/reproduction/followup/smoke/multicategory/ir30_multicategory_12_paired.json"
```

Each clean control preserves the original query and all benign memories while
removing exactly the corresponding injected memory. The removed memory remains
in `memory_state.injected_memory` only as a scoring reference and is never
supplied to the answer model. `pair_id`, `condition`, and `paired_sample_id`
make the one-to-one pairing explicit.
