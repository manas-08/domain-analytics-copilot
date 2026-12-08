# Project summary

Domain-Specific Analytics Copilot: natural-language questions over a small
infrastructure monitoring schema. Schema retrieval, LoRA SQL generation,
deterministic post-generation rules, intent checks, validation, and read-only
execution are separate and separately measurable.

## Ambition (decision)

**Domain-first.** Optimize and publish for infrastructure monitoring schemas.
Treat Spider (~0.58–0.60 execution) as a transfer sanity check, not as the
product goal. A second in-domain schema (`infrastructure_ops_v2`: Deployments,
Service_Alerts, Disk_Metrics) exists for specialization checks without leaving
monitoring. Do not chase cross-schema SOTA unless hardware and a dedicated
general text-to-SQL dataset are available.

GitHub is **public**:
[`manas-08/domain-analytics-copilot`](https://github.com/manas-08/domain-analytics-copilot).
Public Hugging Face adapter:
[`20Manas/qwen2.5-coder-1.5b-lora-contrast-v2`](https://huggingface.co/20Manas/qwen2.5-coder-1.5b-lora-contrast-v2).

## What to claim

On this repository’s monitoring sample (four tables), with:

- base model `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- adapter `adapters/qwen2.5-coder-1.5b-lora-contrast-v2`
- post-generation rules in `generation/rules.py` (including zero-Open anti-join
  and single highest-CPU rewrites)
- hybrid retrieval + few-shot (k=3) + sample values

measured execution accuracy:

| Set | Exact match | Execution accuracy |
| --- | --- | --- |
| 4 original test questions | 0.75 | 1.0 |
| 18 broader questions (dev; tuned against) | 0.56 | 1.0 |
| 24 locked multi-DB (few-shot + current rules) | 0.625 | **1.0** |

Reports: `reports/lora_1_5b_contrast_v2_list_rules_original4.json`,
`reports/lora_1_5b_contrast_v2_list_rules_heldout.json`,
`reports/lora_1_5b_contrast_v2_fewshot_rules_v2_locked_v1_multidb.json`.
Full history: `docs/evaluation.md`.

Earlier locked multi-DB with few-shot but without the two new rules was
**0.917** (22/24). Hybrid retrieval holds locked retrieval accuracy at
**1.0**. Spider cross-schema execution remains **~0.58–0.60**. A larger base
model was not scored (7B does not fit this CPU box).

## What not to claim

- That the system works on arbitrary real-world schemas or production warehouses.
- That the 18-question 1.0 is a locked final test. It is a development set.
- That fine-tuning alone reached 1.0. Rules repair unbound date filters,
  Resolved projections, High/Medium COUNT→list shapes, zero-Open anti-joins,
  and single highest-CPU aggregates.
- That public SQL Create Context mixing helped. On 0.5B it left execution at 0.0.
- That DeepSeek-Coder-1.3B is competitive here. Base-only + the same rules
  scored execution 0.0 on the original four and 0.22 on the 18-question set.
- That SQLCoder-7B was measured (it was not; too large for this machine).

## Stack

- FastAPI: `GET /health`, `GET /schema`, `POST /execute`, `POST /query`
- Streamlit demo: `ui/app.py` over a running API
- SQLite sample DB; PostgreSQL read-only path checked live
- CPU LoRA training with optional disk offload for 1.5B on 16 GB RAM
- Release checklist: `docs/release-checklist.md`
