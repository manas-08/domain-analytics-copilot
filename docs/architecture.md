# Architecture

Fine-tuning, schema retrieval, and SQL execution are separate. A change to one of them does not require the others to change, and an evaluation can turn each one on or off.

```text
question
   |
   v
schema retrieval ---- relevant CREATE TABLE text
   |
   v
SQL generator ------ one statement
   |
   v
post-generation rules ---- deterministic fixes, no model
   |
   v
SQL validation ----- full database catalog, not the retrieved subset
   |
   v
intent checks ------ plausible-wrong shapes (zero-Open, top-1 CPU, counts)
   |
   +-- rejected --> explanation; optional one repair attempt
   |
   v
read-only execution
   |
   v
result-shape checks ---- single-item / non-grouped count mismatches
   |
   v
explanation and optional bar chart, both taken from the rows
```

## Schema retrieval

`schema_retrieval/catalog.py` reflects tables, columns, primary keys, and foreign keys through SQLAlchemy. `schema_retrieval/retrieve.py` ranks tables with hybrid lexical overlap plus light character-trigram re-ranking, then expands foreign-key parents into the prompt budget. It does not load embedding weights (CPU RAM stays free for the generator). The generator receives DDL for the selected tables only.

Validation still sees the full catalog. A statement can mention a real table that retrieval left out, and it can be rejected for a column that does not exist even if the model was shown that table.

## Generation

`generation/prompt.py` builds the user message used for both inference and training. `generation/hf.py` loads the configured Hugging Face model and an optional LoRA adapter on the first call. The API does not load it unless `LOAD_MODEL=true`. The served default is `Qwen/Qwen2.5-Coder-1.5B-Instruct` with `adapters/qwen2.5-coder-1.5b-lora-contrast-v2`.

The generator returns text. It does not open the database and it does not see query results. Retrieved schema text includes example values for text-like columns when a live engine is available (`render_schema_prompt`). Optional few-shot examples come from `generation/fewshot.py` (verified train/validation Q→SQL pairs; locked/test rows stay out). `generation/rules.py` then applies deterministic post-generation fixes (unbound date filters, Resolved projections, High/Medium list-shape repairs, zero-Open anti-joins, single highest-CPU MAX+LIMIT) before validation. `generation/intent.py` rejects leftover plausible-wrong shapes so repair can run; result-shape checks catch single-item questions that still return many rows. If validation, intent, execution, or result-shape fails and the generator implements `repair`, the pipeline makes one repair attempt with the failed SQL and error text.

## Demo UI

`ui/app.py` is a Streamlit page over the running API. It calls `GET /health` and `POST /query`, shows retrieved tables, SQL after rules, rows, explanation, and chart, and surfaces the configured model and adapter from `/health`. It does not load a model and does not replace evaluation.

## Validation and execution

`sql/validate.py` parses with SQLGlot and rejects empty input, multiple statements, writes, and unknown tables or columns. `sql/execute.py` opens SQLite with `mode=ro`, or sets a PostgreSQL transaction to `READ ONLY`. A statement that skips the validator still cannot modify rows through this connection. SQLite queries also have a progress-handler timeout and a row cap.

## Interpretation

`interpret/explain.py` describes the rows that came back and, when the first column is text and the second is numeric, builds a Plotly bar chart. It does not call a model, so the summary cannot introduce servers or counts that are absent from the result.

## Training

`training/prepare_dataset.py` writes JSONL with `question`, `schema_ddl`, `sql`, `schema_id`, and `split`. `training/train_lora.py` reads that file, applies the same prompt helper, and trains a LoRA adapter. It does not import the API or the executor.

## API

| Method | Path | What it calls |
| --- | --- | --- |
| GET | `/health` | Process status, model/adapter when loaded, rules flag |
| GET | `/schema` | Reflection, plus retrieval when `question` is set |
| POST | `/execute` | Validation and execution |
| POST | `/query` | Retrieval, generation, rules, validation, execution, explanation |
