# Domain-Specific Analytics Copilot

Natural-language questions over an infrastructure monitoring database. A language model writes SQL. Schema retrieval, validation, and execution stay separate so each one can be measured on its own.

The first database is SQLite and contains servers, health checks, incidents, and resource metrics. PostgreSQL uses the same reflection, validation, and read-only execution path when `DATABASE_URL` points at a Postgres server. That path was checked against a live Postgres instance; see `reports/postgres.json`.

## Measured limits

The served adapter is `adapters/qwen2.5-coder-1.5b-lora-contrast-v2` on `Qwen/Qwen2.5-Coder-1.5B-Instruct` (also on Hugging Face: [`20Manas/qwen2.5-coder-1.5b-lora-contrast-v2`](https://huggingface.co/20Manas/qwen2.5-coder-1.5b-lora-contrast-v2)). Full history is in `docs/evaluation.md`.

| Held-out set | Exact match | Execution accuracy |
| --- | --- | --- |
| 4 original test questions | 0.75 | 1.0 |
| 18 broader questions (`data/infrastructure_heldout_v2.jsonl`) | 0.56 | 1.0 |
| 24 locked multi-DB (few-shot + current rules) | 0.625 | 1.0 |

Scores include deterministic post-generation rules (unbound date filters removed; Resolved projections narrowed; High/Medium incident COUNT aggregates rewritten to row lists for which/each questions). Without rules the 18-question execution accuracy was 0.78. Do not treat these scores as proof that the model handles arbitrary monitoring SQL outside this schema. Mixing public SQL Create Context into training hurt the 0.5B run. A later wording-only LoRA (contrast-v3) regressed the 18-question score and is not served. Changing the inference prompt without retraining also hurt scores.

## What runs now

- Sample monitoring database, with dates relative to the day it is created.
- Schema retrieval from SQLAlchemy metadata. The model sees only the tables selected for the question.
- SQL validation with SQLGlot: one read-only statement, real tables and columns, no destructive operations.
- Read-only execution, with a timeout and a row cap. SQLite is opened with `mode=ro`.
- Explanations and bar charts built from the returned rows.
- FastAPI endpoints for schema inspection, direct execution, and question answering.
- Optional Streamlit demo over `POST /query`: retrieved tables, SQL after rules, rows, chart, and `/health` model/adapter/rules fields.
- Domain text-to-SQL examples, a cleaning script, and a LoRA training script.
- Evaluation metrics: exact match, execution accuracy, syntax validity, schema correctness, and retrieval accuracy when predictions include `retrieved_tables`.

## Layout

| Path | Role |
| --- | --- |
| `src/analytics_copilot/schema_retrieval` | Reflect the database and choose relevant tables |
| `src/analytics_copilot/generation` | Prompt and optional Hugging Face generator |
| `src/analytics_copilot/sql` | Validate SQL, then execute it read-only |
| `src/analytics_copilot/pipeline.py` | Call the three pieces in order |
| `src/analytics_copilot/api` | FastAPI service |
| `training/` | Dataset cleaning and LoRA training |
| `evaluation/run_eval.py` | Score a predictions file |
| `data/infrastructure_examples.jsonl` | Domain questions and SQL |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Model training and inference need the extra dependencies:

```powershell
pip install -e ".[dev,ml]"
```

Copy `.env.example` to `.env` to change the database URL or turn model loading on.

## Run the API

```powershell
uvicorn analytics_copilot.api.app:app --reload
```

On startup the API creates `data/infrastructure.db` when that file is missing. `LOAD_MODEL` defaults to false, so the process does not download weights. `POST /query` returns 503 until a generator is enabled. `POST /execute` validates and runs SQL without a model.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health

$body = @{
  sql = @"
SELECT s.hostname, COUNT(*) AS failed_checks
FROM Servers s
JOIN Health_Checks h ON s.server_id = h.server_id
WHERE s.environment = 'Production'
  AND h.status = 'Failed'
  AND h.check_timestamp >= :start_date
  AND h.check_timestamp < :end_date
GROUP BY s.hostname
ORDER BY failed_checks DESC
"@
  parameters = @{
    start_date = "2026-10-01 00:00:00"
    end_date = "2026-11-01 00:00:00"
  }
} | ConvertTo-Json

Invoke-RestMethod http://127.0.0.1:8000/execute -Method Post -ContentType "application/json" -Body $body
```

Use the current month's bounds for `start_date` and `end_date`. Sample rows are dated in the month when the database file was created. Delete `data/infrastructure.db` and start the API again to rebuild them.

To answer questions with the compact model:

```powershell
$env:LOAD_MODEL = "true"
uvicorn analytics_copilot.api.app:app --reload
```

The default in `.env.example` is `Qwen/Qwen2.5-Coder-1.5B-Instruct` with `ADAPTER_PATH=adapters/qwen2.5-coder-1.5b-lora-contrast-v2`. The first call loads the weights. On a 16 GB CPU machine, set `MODEL_OFFLOAD_DIR` and `MODEL_CPU_MEMORY_LIMIT` as in `.env.example`.

## Live smoke (model loaded)

With `.env` pointing at contrast-v2 and `LOAD_MODEL=true`:

```powershell
python evaluation/smoke_live_query.py
```

This loads the adapter once, answers one monitoring question through the full
pipeline (retrieval, few-shot, rules, intent, execution), and prints JSON.

## Thin demo UI

With the API already running:

```powershell
pip install -e ".[ui]"
streamlit run ui/app.py
```

The page calls `GET /health` and `POST /query`. It shows retrieved tables, SQL after post-generation rules, rows, explanation, and chart, and surfaces the configured model and adapter when the API has loaded them. Set `COPILOT_API_URL` if the API is not on `http://127.0.0.1:8000`.

## Tests

```powershell
pytest
```

## Data and training

```powershell
python training/prepare_dataset.py
python training/train_lora.py --dataset data/processed/text2sql.jsonl
```

`prepare_dataset.py` reads `data/infrastructure_examples.jsonl`. Add `--include-sql-create-context` to download [SQL Create Context](https://huggingface.co/datasets/b-mc2/sql-create-context) and mix it in. Examples are split by schema id so one database schema does not appear in both train and test. Rows that already set `split` keep that label.

The training script freezes the base model, trains LoRA on `q_proj`, `k_proj`, `v_proj`, and `o_proj`, and masks the prompt so the loss is on the SQL completion. Default rank is 8. This machine is CPU-only with 16 GB of RAM, so start with the 0.5B model and a small `--max-steps` value before a full epoch. QLoRA is not part of this setup.

Spider is listed in the project plan and is not loaded by the script. Its schemas live in separate database files and need their own loader.

## Evaluation

```powershell
python evaluation/seed_eval_variants.py
python evaluation/run_eval.py --predictions predictions.jsonl `
  --database-url sqlite:///data/eval_variants/default.db `
  --database-url sqlite:///data/eval_variants/alt_a.db `
  --database-url sqlite:///data/eval_variants/alt_b.db `
  --report reports/eval.json
```

Each predictions line has `question`, `predicted_sql`, and `gold_sql`. Add `latency_ms` when a model runner measured inference time. The locked claim set is `data/infrastructure_locked_v1.jsonl` (`split: locked`; never train on it). For Spider cross-schema prep and scoring, see `docs/evaluation.md`. The report does not invent latency or memory figures.

## Docker

```powershell
docker compose up --build
```

The image serves the API with model loading off and stores the SQLite file in a volume. It does not include training code or model weights.

## Docs

- `docs/architecture.md` — how the components stay separate
- `docs/model-shortlist.md` — candidate models and which ones were scored
- `docs/evaluation.md` — metrics, locked/multi-DB/cross-schema protocol, measured runs
- `docs/project-summary.md` — short honest summary for the measured stack
- `docs/release-checklist.md` — Hugging Face / open-source publish checklist
- `docs/model-card-contrast-v2.md` — draft model card (Apache-2.0 base)
- `docs/rule-attribution.md` — adapter vs rules score split
- `data/ops_locked_v1.jsonl` — second monitoring schema locked set (`seed_ops`)
