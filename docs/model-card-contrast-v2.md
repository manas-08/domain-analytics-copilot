# Model card: qwen2.5-coder-1.5b-lora-contrast-v2

Domain research LoRA for infrastructure-monitoring text-to-SQL. Not a general
warehouse SQL model.

## Model details

| Field | Value |
| --- | --- |
| Base model | [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) |
| Adapter | `adapters/qwen2.5-coder-1.5b-lora-contrast-v2` |
| Method | LoRA (`r=8`, `alpha=16`, targets `q/k/v/o_proj`) |
| Intended schema | `Servers`, `Health_Checks`, `Incidents`, `Resource_Metrics` |
| Served stack | adapter + post-generation rules + hybrid retrieval + few-shot (k=3) + sample values + intent checks |

## License

- Base model license: **Apache License 2.0** (Alibaba Cloud / Qwen).
- This LoRA is a derivative of that base. Redistribution must keep Apache-2.0
  notices and attribute the base model.
- Hugging Face adapter is public (Apache-2.0 derivative).
  Companion code: [`manas-08/domain-analytics-copilot`](https://github.com/manas-08/domain-analytics-copilot).

## Intended use

- Natural-language questions over the sample monitoring schema in this repo.
- Research / demo of measurable domain text-to-SQL on CPU.

## Out of scope

- Arbitrary production warehouses or unknown schemas.
- Claiming Spider / cross-schema readiness (execution ≈ 0.58–0.60 on the
  120-question subset).
- Using adapter scores without the deterministic rules path.

## Metrics (cite these)

| Set | Exact match | Execution | Notes |
| --- | --- | --- | --- |
| Original 4 test | 0.75 | 1.0 | development |
| 18 held-out (dev) | 0.56 | 1.0 | rules contribute; tuned against |
| Locked multi-DB + few-shot + rules v2 | 0.625 | **1.0** | honest domain claim |
| Same locked, few-shot, pre–rules-v2 | 0.54 | **0.917** | shows rule attribution |
| Spider 120 subset | ~0.05–0.14 | ~0.58–0.60 | transfer sanity check |

Reports live under `reports/`. Rule attribution: `docs/rule-attribution.md`.

## How to run

See repository `README.md`. Weights stay under `adapters/` locally (gitignored).
Load with `LOAD_MODEL=true` and `ADAPTER_PATH=adapters/qwen2.5-coder-1.5b-lora-contrast-v2`.

## Ethical / safety notes

- Execution path is read-only; validation rejects writes.
- Explanations are grounded in returned rows only.
