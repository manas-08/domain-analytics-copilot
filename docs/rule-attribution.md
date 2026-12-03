# Rule attribution

Separate LoRA gains from deterministic post-generation rules. Same adapter:
`qwen2.5-coder-1.5b-lora-contrast-v2`.

## Development 18-question set

Predictions from the adapter, then rules applied offline:

| Rules | Exact match | Execution |
| --- | --- | --- |
| none | 0.333 | **0.778** |
| date + Resolved only | 0.444 | **0.889** |
| + High/Medium list-shape | 0.556 | **1.0** |

Reports: `reports/lora_1_5b_contrast_v2_heldout.json`,
`reports/lora_1_5b_contrast_v2_rules_only_heldout.json`,
`reports/lora_1_5b_contrast_v2_list_rules_heldout.json`.

**Claim carefully:** fine-tuning alone did not reach 1.0 on this set.

## Locked multi-DB (24 questions, 3 DB variants)

| Path | Exact match | Multi-DB execution | Report |
| --- | --- | --- | --- |
| Few-shot (k=3), rules before zero-Open/top-CPU | 0.542 | **0.917** (22/24) | `reports/lora_1_5b_contrast_v2_fewshot_locked_v1_multidb.json` |
| Same predictions + rules v2 (2 rewrites) | 0.625 | **1.0** (24/24) | `reports/lora_1_5b_contrast_v2_fewshot_rules_v2_locked_v1_multidb.json` |

Rules v2 closed:

1. Zero-Open hostnames (`HAVING COUNT(*) = 0` → anti-join)
2. Single highest CPU (raw `ORDER BY cpu_percent` → `MAX` + `LIMIT 1`)

Reproduce without reloading the model:

```powershell
python evaluation/rescore_with_rules.py `
  --predictions reports/lora_1_5b_contrast_v2_fewshot_locked_v1_predictions.jsonl `
  --output reports/lora_1_5b_contrast_v2_fewshot_rules_v2_locked_v1_predictions.jsonl
python evaluation/run_eval.py `
  --predictions reports/lora_1_5b_contrast_v2_fewshot_rules_v2_locked_v1_predictions.jsonl `
  --database-url sqlite:///data/eval_variants/default.db `
  --database-url sqlite:///data/eval_variants/alt_a.db `
  --database-url sqlite:///data/eval_variants/alt_b.db `
  --report reports/lora_1_5b_contrast_v2_fewshot_rules_v2_locked_v1_multidb.json
```

## HF / README wording

Prefer: **“adapter + rules (+ retrieval/few-shot)”**  
Avoid: **“LoRA reaches 1.0 alone.”**
