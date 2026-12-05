# Release checklist (Hugging Face / open source)

Publish as a **domain research adapter**, not a general text-to-SQL model.
Ambition: domain-first monitoring schema (see `docs/project-summary.md`).

## License note

Base model `Qwen/Qwen2.5-Coder-1.5B-Instruct` is **Apache-2.0**. A LoRA
derivative may be redistributed under compatible terms with attribution.
Keep the GitHub repository **private** until an intentional public code release.
The Hugging Face adapter may be **public**.

Model card draft: `docs/model-card-contrast-v2.md`.
Rule attribution: `docs/rule-attribution.md`.

## Before upload

1. Confirm only `adapters/qwen2.5-coder-1.5b-lora-contrast-v2` is published.
   Keep failed/historical adapters (contrast-v3, 0.5B experiments) local or
   clearly marked “not served.”
2. Confirm Qwen2.5-Coder license terms allow redistributing a LoRA derivative.
3. Write a model card that states:
   - base model id and adapter id
   - intended schema (four monitoring tables)
   - locked multi-DB execution **1.0** with current rules + few-shot
     (`reports/lora_1_5b_contrast_v2_fewshot_rules_v2_locked_v1_multidb.json`)
   - Spider transfer ~**0.58–0.60** (not production-ready elsewhere)
   - rules / retrieval / few-shot are part of the served path
4. Ship reproduction commands for locked multi-DB and Spider subset scoring.
5. Put the repo under git with a clear tag (adapter + rules version).
6. Exclude secrets, `.env`, and local offload directories from the upload.

## Model card claims to avoid

- “Works on any database / warehouse”
- Quoting development-set 1.0 without the locked/Spider caveats
- Implying LoRA alone reached 1.0 without rules

## Minimum artifact set

- Adapter weights + `adapter_config.json`
- Link to this repository (pipeline, rules, eval)
- Model card with metrics table and limitations
- License file compatible with the base model

## Upload command (public HF, contrast-v2 only)

Staging folder (no checkpoints): `release/hf-contrast-v2/`

```powershell
hf auth login
hf upload 20Manas/qwen2.5-coder-1.5b-lora-contrast-v2 release/hf-contrast-v2 `
  --type model `
  --commit-message "Publish contrast-v2 LoRA + honest domain model card"
```

Omit `--private` so the model is public. Do not upload contrast-v3 or 0.5B adapters.

## Optional follow-ups (not blockers)

- Quantized inference path for larger bases
- Broader monitoring schemas beyond the sample four tables
- Cross-schema work only if explicitly re-scoped beyond domain-first
