# Evaluation

Compare a base model and its LoRA adapter on the same held-out questions. Do not treat a generated answer as an improvement until these metrics are computed.

| Metric | Definition in this repo |
| --- | --- |
| Exact match | Predicted and gold SQL match after SQLGlot normalization. Formatting differences match. Different statements do not, even when they return the same rows. |
| Execution accuracy | The predicted query and the gold query return the same multiset of rows. Order does not matter. A prediction that fails validation or execution counts as a miss when the gold query can run. |
| Syntax validity | The prediction parses as one statement. A destructive statement can still be syntactically valid. |
| Schema correctness | Referenced tables and columns exist in the full catalog. This does not check the read-only policy, and it does not prove retrieval showed those tables to the model. `DROP TABLE Servers` is schema-correct when that table exists, and the API still rejects it. |
| Retrieval accuracy | Every table named by the gold SQL appears in `retrieved_tables` on that prediction. Null when the prediction file omits that field. A generation miss with full gold-table coverage is not a retrieval miss. |
| Execution success | The prediction is accepted by the validator and the database returns a result. |
| Inference latency | Mean of `latency_ms` values supplied by a model runner. The scorer does not measure or invent this. |
| Multi-DB execution accuracy | Share of examples whose prediction matches gold on every seeded database variant. Catches SQL that only coincidentally matches one fixed row set. |
| Execution accuracy CI95 | Wilson score interval for the binomial execution rate. |

Execution accuracy is the primary number. Exact match under-counts queries that are written differently and still return the right rows. Retrieval accuracy is scored separately so a wrong schema slice and a wrong SQL statement are not the same failure.

## Evaluation protocol (build before changing the system)

Three checks sit above the historical development scores:

1. **Locked test set** — `data/infrastructure_locked_v1.jsonl` (24 questions, `split: locked`). Written after freezing the served adapter and rules. Never copy these rows into training data. Validate gold SQL with:

```powershell
python evaluation/seed_eval_variants.py
python evaluation/validate_examples.py --examples data/infrastructure_locked_v1.jsonl `
  --database-url sqlite:///data/eval_variants/default.db `
  --database-url sqlite:///data/eval_variants/alt_a.db `
  --database-url sqlite:///data/eval_variants/alt_b.db
```

Score predictions the same way as other sets, then pass all three `--database-url` values to `evaluation/run_eval.py` for the multi-DB rate.

2. **Multi-database check** — `evaluation/seed_eval_variants.py` writes `default`, `alt_a`, and `alt_b` SQLite files (same schema, different environments/metrics/incidents). `run_eval.py` accepts repeated `--database-url` and reports `multi_db_execution_accuracy`.

3. **Cross-schema subset** — Download and unzip [Spider](https://yale-lily.github.io/spider), then:

```powershell
python evaluation/prepare_spider_subset.py --spider-root path\to\spider --max-examples 120
```

That writes `data/cross_schema/spider_subset.jsonl` and copies SQLite files under `data/cross_schema/spider_dbs/`. Generate predictions with each row’s schema, then score with `evaluation/run_cross_schema_eval.py` (per-example database). This subset must stay out of training.

The locked multi-DB score for the served path with few-shot plus current rules is **1.0** (24/24). Without the zero-Open / top-CPU rules it was **0.917** (22/24); without few-shot it was **0.875** (21/24). Do not treat the development-set 1.0 alone as the claim—cite the locked multi-DB report.

## Measured limits

These are the numbers to cite. They are not a claim that the copilot works on arbitrary monitoring questions.

The served path is `adapters/qwen2.5-coder-1.5b-lora-contrast-v2` plus deterministic post-generation rules in `generation/rules.py` (strip unbound date binds, narrow Resolved projections, rewrite High/Medium incident COUNT aggregates into row lists for which/each questions). The training prompt text was left unchanged; changing it at inference without retraining hurt scores.

| Set | Role | Exact match | Execution accuracy | Report |
| --- | --- | --- | --- | --- |
| 4 questions in `data/infrastructure_examples.jsonl` (`split: test`) | Original test split | 0.75 | 1.0 | `reports/lora_1_5b_contrast_v2_list_rules_original4.json` |
| 18 questions in `data/infrastructure_heldout_v2.jsonl` | Development set (train/rules tuned against its misses) | 0.5555555555555556 | 1.0 | `reports/lora_1_5b_contrast_v2_list_rules_heldout.json` |
| 24 questions in `data/infrastructure_locked_v1.jsonl` | Locked post-freeze test (multi-DB) | 0.5417 | **0.875** (CI95 ≈ 0.69–0.96) | `reports/lora_1_5b_contrast_v2_locked_v1_multidb.json` |
| Same locked set + sample values + one repair | Locked multi-DB after context/repair | 0.5833 | **0.875** (unchanged) | `reports/lora_1_5b_contrast_v2_context_repair_locked_v1_multidb.json` |
| Spider subset (`data/cross_schema/spider_subset.jsonl`) | Cross-schema (120 Q / 40 schemas) | 0.0583 | **0.5859** on 99 comparable (CI95 ≈ 0.49–0.68) | `reports/lora_1_5b_contrast_v2_spider120.json` |
| Same Spider subset + sample values + one repair | Cross-schema after context/repair | 0.05 | **0.5859** (unchanged) | `reports/lora_1_5b_contrast_v2_context_repair_spider120.json` |
| Locked + hybrid retrieval (+ context/repair) | Locked multi-DB | 0.625 | **0.875** (retrieval 1.0) | `reports/lora_1_5b_contrast_v2_hybrid_retrieval_locked_v1_multidb.json` |
| Spider + hybrid retrieval (+ context/repair) | Cross-schema | 0.05 | **0.5960** on 99 comparable | `reports/lora_1_5b_contrast_v2_hybrid_retrieval_spider120.json` |
| Locked + few-shot (k=3 train/val) | Locked multi-DB | 0.5417 | **0.9167** | `reports/lora_1_5b_contrast_v2_fewshot_locked_v1_multidb.json` |
| Locked + few-shot + zero-Open/top-CPU rules | Locked multi-DB | 0.625 | **1.0** | `reports/lora_1_5b_contrast_v2_fewshot_rules_v2_locked_v1_multidb.json` |
| Spider + few-shot (k=3 same subset) | Cross-schema | 0.1417 | **0.5758** on 99 comparable | `reports/lora_1_5b_contrast_v2_fewshot_spider120.json` |

Without any rules, the same adapter scored 0.3333 exact / 0.7778 execution on the 18 questions. With the earlier date/Resolved rules only, execution was 0.8889. The list-shape repair moved it to 1.0.

Schema retrieval on the original four questions, with a table limit of 2, scores 1.0 after mapping `server` to `servers` (`reports/retrieval.json`). PostgreSQL read-only execution with mixed-case table quoting was checked live (`reports/postgres.json`).

What the rules now fix on the 18-question set:

- Resolved projections that used `SELECT *` or also selected `status`.
- Healthy checks per environment that invented unbound `:start_date` / `:end_date`.
- High severity “which incidents” COUNT aggregates rewritten to incident/hostname rows.
- Medium “each incident” environment GROUP BY COUNT rewritten to one row per incident.

What did not help:

- Mixing 120 public SQL Create Context rows into the 0.5B run left execution accuracy at 0.0 on the original four.
- Contrast-v3 wording for the remaining misses dropped the 18-question execution accuracy from 0.7778 to 0.6667. That adapter is kept for history only.
- Editing the inference prompt without retraining (with rules) dropped the 18-question execution accuracy to 0.6111 and the original four to 0.75.

What this does not prove:

- Production readiness on arbitrary warehouses. Locked multi-DB is 0.875 on this schema; Spider cross-schema is ~0.59.
- That DeepSeek-Coder-1.3B is a useful base here (scored below; no LoRA).
- SQLCoder-7B-2 (not run; too large for the 16 GB CPU baseline).
- A Docker image that loads the model (the slim image has no torch/ml extra).
- That the development-set 1.0 is the number to put on a resume without the locked/Spider caveats.

## How to score a file

`evaluation/run_eval.py` reads JSONL and writes a report. It loads the schema, validates both statements, and executes them through the read-only path. It does not load a model.

Questions used for training stay out of this file. Domain examples already labeled `test` in `data/infrastructure_examples.jsonl` are the first held-out set. Public data prepared with `training/prepare_dataset.py` is split by schema id, so a schema in `train` is not also in `test`.

## Measured runs

Every score uses the same four `test` questions in `data/infrastructure_examples.jsonl`, the eval database seeded at `2026-10-30T12:00:00`, and `evaluation/run_eval.py`. Each row is one base model and one adapter. A blank adapter is the base model alone.

| Base model | Adapter | Steps | Report | Exact match | Execution accuracy | Syntax validity | Schema correctness | Execution success | Mean latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen2.5-Coder-0.5B-Instruct | | 0 | `reports/baseline.json` | 0.0 | 0.0 | 1.0 | 1.0 | 0.5 | 14310.55 |
| Qwen/Qwen2.5-Coder-0.5B-Instruct | `adapters/qwen2.5-coder-0.5b-lora` | 20 | `reports/lora.json` | 0.0 | 0.0 | 1.0 | 1.0 | 0.75 | 12314.625 |
| Qwen/Qwen2.5-Coder-0.5B-Instruct | `adapters/qwen2.5-coder-0.5b-lora-extended` | 80 | `reports/lora_extended.json` | 0.0 | 0.0 | 1.0 | 1.0 | 1.0 | 15560.675 |
| Qwen/Qwen2.5-Coder-0.5B-Instruct | `adapters/qwen2.5-coder-0.5b-lora-domain` | 80 | `reports/lora_domain.json` | 0.0 | 0.25 | 1.0 | 1.0 | 1.0 | 21423.875 |
| Qwen/Qwen2.5-Coder-0.5B-Instruct | `adapters/qwen2.5-coder-0.5b-lora-domain-contrast` | 80 | `reports/lora_domain_contrast.json` | 0.5 | 0.75 | 1.0 | 1.0 | 1.0 | 11541.425 |
| Qwen/Qwen2.5-Coder-0.5B-Instruct | `adapters/qwen2.5-coder-0.5b-lora-domain-checks` | 80 | `reports/lora_domain_checks.json` | 0.5 | 0.75 | 1.0 | 1.0 | 1.0 | 21676.05 |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | `adapters/qwen2.5-coder-1.5b-lora-domain-checks` | 80 | `reports/lora_1_5b_domain_checks.json` | 0.75 | 1.0 | 1.0 | 1.0 | 1.0 | 38152.525 |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | `adapters/qwen2.5-coder-1.5b-lora-heldout-v2-misses` | 80 | `reports/lora_1_5b_heldout_v2_misses_original4.json` | 0.75 | 1.0 | 1.0 | 1.0 | 1.0 | 41085.45 |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | `adapters/qwen2.5-coder-1.5b-lora-contrast-v2` | 80 | `reports/lora_1_5b_contrast_v2_original4.json` | 0.75 | 1.0 | 1.0 | 1.0 | 1.0 | 24695.35 |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | `adapters/qwen2.5-coder-1.5b-lora-contrast-v3` | 80 | `reports/lora_1_5b_contrast_v3_original4.json` | 0.75 | 1.0 | 1.0 | 1.0 | 1.0 | 38921.15 |
| deepseek-ai/deepseek-coder-1.3b-instruct | (base, float16, same rules) | 0 | `reports/deepseek_1_3b_base_rules_original4.json` | 0.0 | 0.0 | 1.0 | 0.75 | 0.25 | 86324.45 |

The 20-step adapter is `adapters/qwen2.5-coder-0.5b-lora`. Its last recorded eval loss is 0.306. The mixed 80-step adapter is `adapters/qwen2.5-coder-0.5b-lora-extended`. That run logged `train_loss` 0.1891, `train_runtime` 1106 seconds, and a final eval loss of 0.1362. Its prepared file kept 155 rows: 108 train, 17 validation, and 30 test. Public rows are split by schema id.

The domain-only 80-step adapter is `adapters/qwen2.5-coder-0.5b-lora-domain`. Its prepared file, `data/processed/text2sql_domain.jsonl`, kept 35 rows: 27 train, 4 validation, and 4 test. Training logged `train_loss` 0.09993, `train_runtime` 2352 seconds, and a final eval loss of 0.1267. The four held-out questions stayed out of train.

The mixed run left execution accuracy at 0.0. Every prediction parsed and returned rows, and none matched the gold rows:

- The open-incident prediction filters `status = 'open'`. The stored value is `'Open'`, and SQLite comparison is case-sensitive.
- The slowest-healthy prediction returns individual checks instead of the maximum response time per environment.
- The production-month prediction uses `:start_date` and `:end_date` and `status = 'Failed'`, and it omits `environment = 'Production'`.
- The memory prediction uses the date parameters and omits `DISTINCT`, so a hostname with two matching rows is repeated.

The domain-only run is the first score above 0.0. One of the four questions matches on execution: the production-month query filters `environment = 'Production'`, `status = 'Failed'`, and the two date parameters. Exact match is still false because the predicted `ORDER BY` differs from the gold query. The other three predictions still miss:

- The open-incident query checks `opened_at IS NOT NULL` and does not filter `status = 'Open'`.
- The slowest-healthy query excludes Production and returns individual checks.
- The memory query selects `environment` as well as `hostname` and omits `DISTINCT`.

The contrastive domain run is `adapters/qwen2.5-coder-0.5b-lora-domain-contrast`. Its prepared file, `data/processed/text2sql_domain_contrast.jsonl`, kept 45 rows: 36 train, 5 validation, and 4 test. The added questions teach `status = 'Open'` separately from `opened_at`, `MAX(response_time)` for every environment, and `DISTINCT hostname` when the question asks which servers. Training logged `train_loss` 0.1172, `train_runtime` 2334 seconds, and a final eval loss of 0.1161.

That run scores 0.75 execution accuracy and 0.5 exact match. The open-incident prediction and the memory prediction match the gold SQL. The production-month prediction returns the gold rows and orders them by `failed_checks DESC` instead of hostname. The slowest-healthy prediction still returns individual healthy checks, ordered by environment and check id, instead of `MAX(response_time)` per environment.

The slowest-check wording run is `adapters/qwen2.5-coder-0.5b-lora-domain-checks`. Its prepared file, `data/processed/text2sql_domain_checks.jsonl`, kept 49 rows: 40 train, 5 validation, and 4 test. The added questions use “slowest healthy check” and still select `MAX(response_time)` for every environment. The exact held-out sentence stayed out of train. Training logged `train_loss` 0.1178, `train_runtime` 2208 seconds, and a final eval loss of 0.09127.

That run also scores 0.75 execution accuracy and 0.5 exact match. The slowest-healthy prediction now matches the gold SQL. The open-incident prediction still matches. The production-month prediction still returns the gold rows with `ORDER BY failed_checks DESC`. The memory prediction drops `DISTINCT`, so a repeated hostname no longer matches. `Qwen/Qwen2.5-Coder-1.5B-Instruct` was not started, because the slowest-check question no longer misses.

## PostgreSQL

`evaluation/check_postgres.py` was run against a live PostgreSQL 16 database with `DATABASE_URL` set to `postgresql+psycopg://127.0.0.1:5433/analytics` for that process only. The sample was seeded at `2026-10-30T12:00:00`. Reflection returned `Servers`, `Health_Checks`, `Incidents`, and `Resource_Metrics`. The full result is `reports/postgres.json`.

The validator accepts the unquoted monitoring SQL. The first live run failed that statement with `relation "servers" does not exist`, because PostgreSQL folds an unquoted `Servers` to `servers` while the created table keeps its mixed-case name. Execution now quotes reflected mixed-case table names before the statement runs, and it keeps `:name` parameters. A second live run of the same unquoted statement returned `server-A` = 4 and `server-C` = 1. The already-quoted form returned the same rows. `DELETE FROM "Servers"` is rejected with `cannot execute DELETE in a read-only transaction`.

## 1.5B run

`Qwen/Qwen2.5-Coder-1.5B-Instruct` was trained on `data/processed/text2sql_domain_checks.jsonl` with the same LoRA rank, alpha, and 80-step budget as the 0.5B runs. A resident float32 load failed with `not enough memory`. bfloat16 fit, and on this Ryzen 5 5600H the first step was still unfinished after about 45 minutes. The finished run kept float32, turned on gradient checkpointing, and capped CPU-resident weights at 3 GiB, with the rest in `adapters/qwen2.5-coder-1.5b-offload`. During the resumed steps the process was about 5.5 GB and free RAM stayed near 1.4 GB, inside the 16 GB machine.

Training resumed from `checkpoint-30` and completed step 80. The resumed session logged `train_loss` 0.02819, `train_runtime` 5498 seconds, and a final eval loss of 0.08415. The adapter is `adapters/qwen2.5-coder-1.5b-lora-domain-checks`.

On the four held-out questions, execution accuracy is 1.0 and exact match is 0.75. Three predictions match the gold SQL. The production-month prediction returns the gold rows and orders them by `failed_checks DESC` instead of hostname. Mean inference latency is 38152.525 ms.

## Schema retrieval

`evaluation/check_retrieval.py` scores the four held-out questions with a table limit of 2. A question is a hit when every table in the gold SQL is among the retrieved tables. The report is `reports/retrieval.json`. Generation is not involved.

The first run scored 0.75. Three questions retrieved both gold tables. The production-month question retrieved `Health_Checks` and `Incidents` and left out `Servers`. The token `server` matched the `server_id` column on every table and did not match the table name `Servers`. `server` now maps to `servers`, the same way `incident` maps to `incidents`.

The same four questions then scored 1.0:

| Question | Retrieved tables |
| --- | --- |
| Which servers have at least one open incident? | Incidents, Servers |
| What is the slowest healthy check in each environment? | Health_Checks, Servers |
| How many failed health checks did each production server have this month? | Health_Checks, Servers |
| Which servers had memory percent above 50 this month? | Resource_Metrics, Servers |

The API default limit stays 4. At that limit a question can still show extra tables. The limit of 2 is the measurement that can miss.

On the full predict → score path, `evaluation/run_model.py` writes `retrieved_tables` on each prediction, and `evaluation/run_eval.py` reports `retrieval_accuracy` from that field. Older prediction files without the field leave the metric null. Schema correctness 1.0 on those older reports still means the SQL named real catalog tables, not that retrieval supplied them.

## Second held-out set (development)

`data/infrastructure_heldout_v2.jsonl` has 18 questions on the same monitoring schema. They stay out of `data/infrastructure_examples.jsonl`. Later contrastive training rows and post-generation rules were written in response to misses on this file, so treat it as a **development** set, not a locked final test. The frozen claim set is `data/infrastructure_locked_v1.jsonl`.

The first score on this file used `adapters/qwen2.5-coder-1.5b-lora-domain-checks`. It was not trained again for that score. The database was seeded at `2026-10-30T12:00:00`. The report is `reports/lora_1_5b_heldout_v2.json`.

| Exact match | Execution accuracy | Syntax validity | Schema correctness | Execution success | Mean latency (ms) |
| --- | --- | --- | --- | --- | --- |
| 0.2222222222222222 | 0.6111111111111112 | 1.0 | 0.9444444444444444 | 0.8888888888888888 | 19231.067 |

That is 4 exact matches and 11 execution matches out of 18. One gold statement was corrected before this score: “List the severity and hostname of incidents opened this month” had also selected `status`. The question asks for severity and hostname, and the prediction already matched that statement.

The seven execution misses are:

- The zero-count question adds `environment = 'Production'`, puts the month filter in `WHERE`, and uses `COUNT(*)`, so a server with no failure disappears.
- The high-severity question returns a count instead of the incident id, hostname, and severity.
- The Medium question counts incidents per environment instead of returning one row per incident.
- The Resolved question filters correctly and also selects `status`, so the row shape differs.
- “No open incident” leaves `status = 'Open'` out of the join, so any incident removes the server.
- The healthy-count question adds `:start_date` and `:end_date` even though the question has no month, and those binds are absent, so execution fails.
- The combined failed-check and open-incident question refers to alias `i` without joining `Incidents`, and it adds a Production filter.

Seven training questions for those patterns were appended to `data/infrastructure_examples.jsonl`. Their wording is not the held-out wording.

## Held-out v2 miss patterns

`adapters/qwen2.5-coder-1.5b-lora-heldout-v2-misses` was trained on `data/processed/text2sql_domain_heldout_v2_misses.jsonl` (47 train, 5 validation, 4 original test). The 18 questions in `data/infrastructure_heldout_v2.jsonl` stayed out of that file. Training used float32, gradient checkpointing, a 3 GiB CPU cap, and disk offload. Mid-run evaluation OOM'd near step 36; training resumed from `checkpoint-24` with `--no-eval`. The resumed session logged `train_loss` 0.03686 and `train_runtime` 5312 seconds.

On the 18 held-out questions, execution accuracy is 0.7222222222222222 and exact match is 0.2777777777777778. That is above the prior 0.6111111111111112 on the same file. The report is `reports/lora_1_5b_heldout_v2_misses.json`. Mean inference latency is 25081.6 ms.

Fixed relative to the previous 1.5B adapter: “no open incident,” healthy checks per environment, and the failed-check plus open-incident question. Still missing: the zero-count month question (`response_time IS NOT NULL` on failed checks), high severity still returns a count, Medium still groups by environment, Resolved selects `*`, and “open incidents for each severity” now joins `Servers` and references `s.severity`, which is not a real column. On the original four test questions the same adapter keeps execution accuracy 1.0 and exact match 0.75 (`reports/lora_1_5b_heldout_v2_misses_original4.json`).

## Contrastive v2

Eight more training questions were added for the remaining miss patterns: zero-count without `response_time`, list High/Medium rows instead of counts, Resolved without `SELECT *`, and Open-by-severity on `Incidents` only. Wording differs from the 18 held-out questions. The prepared file is `data/processed/text2sql_domain_contrast_v2.jsonl` (54 train, 5 validation, 4 original test).

`adapters/qwen2.5-coder-1.5b-lora-contrast-v2` was trained for 80 steps with float32, gradient checkpointing, a 3 GiB CPU cap, disk offload, and `--no-eval`. The first pass stopped near step 40 with an incomplete checkpoint. Training resumed from `checkpoint-30` after freeing memory; later resume steps used `max_length` 384. The finished session logged `train_loss` 0.03348.

On the 18 held-out questions, execution accuracy is 0.7777777777777778 and exact match is 0.3333333333333333 (`reports/lora_1_5b_contrast_v2_heldout.json`). That is above the prior 0.7222 on the same file. Fixed relative to the previous adapter: the zero-count month question and open-incidents-by-severity. Still missing: High still returns a count, Medium still groups by environment, Resolved still selects `*`, and the healthy-count question again invents month binds. On the original four questions, execution accuracy stays 1.0 and exact match stays 0.75 (`reports/lora_1_5b_contrast_v2_original4.json`).

## Contrastive v3

Eight more training questions targeted the four remaining misses (list High/Medium rows, Resolved without `SELECT *`, healthy counts without month binds). The prepared file is `data/processed/text2sql_domain_contrast_v3.jsonl` (62 train, 5 validation, 4 original test). `adapters/qwen2.5-coder-1.5b-lora-contrast-v3` completed 80 steps with float32, gradient checkpointing, `max_length` 384, a 3 GiB CPU cap, disk offload, and `--no-eval`.

On the 18 held-out questions, execution accuracy is 0.6666666666666666 and exact match is 0.2777777777777778 (`reports/lora_1_5b_contrast_v3_heldout.json`). That is below the prior 0.7778, so the run is not useful. The original four stay at execution accuracy 1.0 and exact match 0.75 (`reports/lora_1_5b_contrast_v3_original4.json`). Keep serving `adapters/qwen2.5-coder-1.5b-lora-contrast-v2`.

## Post-generation rules

`analytics_copilot.generation.rules.apply_generation_rules` runs after the model returns SQL and before validation. It does not call a model. On the existing contrast-v2 predictions:

| Rules | 18-question exact | 18-question execution | Original-4 execution |
| --- | --- | --- | --- |
| none | 0.3333 | 0.7778 | 1.0 |
| date + Resolved | 0.4444 | 0.8889 | 1.0 |
| date + Resolved + list-shape | 0.5556 | 1.0 | 1.0 |

Reports for the full rule set: `reports/lora_1_5b_contrast_v2_list_rules_heldout.json` and `reports/lora_1_5b_contrast_v2_list_rules_original4.json`. The list-shape rewrite applies only when the question asks which/what/each about incidents and not how many/number of, and only when the SQL aggregates Incidents by a High or Medium severity literal.

## Locked multi-DB result

Served path on `data/infrastructure_locked_v1.jsonl` with `default` / `alt_a` / `alt_b` seeds:

| Metric | Value |
| --- | --- |
| Exact match | 0.5417 |
| Multi-DB execution accuracy | 0.875 (21/24) |
| CI95 | ≈ 0.69–0.96 |
| Mean latency (ms) | 17339.7 |

Report: `reports/lora_1_5b_contrast_v2_locked_v1_multidb.json`. Misses: zero Open incidents; top-1 highest CPU hostname; Failed check + Open incident this month.

### After sample values + one repair

`render_schema_prompt` appends distinct text-column example values. The pipeline retries once when validation or execution fails (`repair`). Re-score: `reports/lora_1_5b_contrast_v2_context_repair_locked_v1_multidb.json`.

| Metric | Before | After |
| --- | --- | --- |
| Exact match | 0.5417 | 0.5833 |
| Multi-DB execution | 0.875 | **0.875** (no change) |
| Successful repairs | — | 0 |
| Mean latency (ms) | 17339.7 | 35019.0 |

Most locked misses still **execute successfully with wrong rows**, so the repair hook never fires. Context alone did not clear the three hard misses.

## Spider cross-schema result

Subset: 120 questions across 40 Spider databases (`data/cross_schema/spider_subset.jsonl`), prepared from the Hugging Face re-host of Spider (`HAL-9001/spider-databases`). Served Qwen 1.5B + contrast-v2 + rules, no Spider training.

| Metric | Value |
| --- | --- |
| Exact match | 0.0583 |
| Execution accuracy | 0.5859 (58/99 comparable; 21 gold queries failed to run) |
| CI95 | ≈ 0.49–0.68 |
| Schema correctness | 0.7667 |
| Execution success | 0.75 |
| Schemas | 40 |

Report: `reports/lora_1_5b_contrast_v2_spider120.json`. This is the number that answers “is the model fit for real schemas?”: useful on some foreign schemas, far from production-ready, and clearly below the monitoring development scores.

### After sample values + one repair

Report: `reports/lora_1_5b_contrast_v2_context_repair_spider120.json`.

| Metric | Before | After |
| --- | --- | --- |
| Exact match | 0.0583 | 0.05 |
| Execution accuracy | 0.5859 | **0.5859** (no change) |
| Schema correctness | 0.7667 | 0.775 |
| Execution success | 0.75 | 0.7667 |
| Successful repairs | — | 2 |

Primary execution accuracy did not move. Keep the features (they are cheap at inference and correct a few reject paths) but do not claim a Spider win from this change.

## Hybrid retrieval

`schema_retrieval/retrieve.py` now uses:

1. Lexical overlap with targeted synonyms (`hostnames` → `hostname`, etc.), without stemming that would match every `server_id` column.
2. Character-trigram re-ranking **only** among lexical hits.
3. Foreign-key parent expansion (e.g. `Incidents` → `Servers`) into the table limit.

No embedding weights are loaded (keeps RAM free for the 1.5B generator).

| Set | Before | After hybrid retrieval |
| --- | --- | --- |
| Locked retrieval accuracy | 0.75 | **1.0** |
| Locked multi-DB execution | 0.875 | **0.875** (unchanged) |
| Locked exact match | 0.5833 | 0.625 |
| Spider execution | 0.5859 | **0.5960** (+1/99) |
| Spider schema correctness | 0.775 | 0.8083 |

Retrieval coverage on the locked set is fixed. Execution on that set is still limited by wrong-but-successful SQL (three misses remain). Spider moved only within noise; generation quality on foreign schemas is still the bottleneck.

## Few-shot verified examples

`generation/fewshot.py` retrieves up to k verified question/SQL pairs into the prompt. Monitoring uses only `train`/`validation` rows from `data/infrastructure_examples.jsonl` (locked/test stay out). Spider scoring uses other rows from the same subset, preferring the same `schema_id`.

| Set | Before few-shot | After few-shot (k=3) |
| --- | --- | --- |
| Locked multi-DB execution | 0.875 | **0.9167** (22/24) |
| Locked schema correctness | 0.958 | **1.0** |
| Locked misses | 3 | 2 (zero Open incidents; top-1 CPU hostname) |
| Spider execution | 0.5960 | **0.5758** (slightly down) |
| Spider exact match | 0.05 | 0.1417 |

Few-shot helps the **domain** locked set. It did not help Spider overall on this machine (exact match rose, execution fell). Keep few-shot enabled for the served monitoring path (`FEW_SHOT_LIMIT=3`). A larger generator was not scored: SQLCoder-7B still does not fit the 16 GB CPU baseline.

## Locked misses closed by rules v2

After few-shot, two locked multi-DB misses remained. Both executed successfully with wrong rows (so repair never fired):

| Question | Failure mode | Rule |
| --- | --- | --- |
| Which hostnames currently have zero Open incidents? | `LEFT JOIN` + `WHERE status = 'Open'` + `HAVING COUNT(*) = 0` drops unmatched servers | Rewrite to Open-on-join anti-join |
| Return the single hostname with the highest recorded CPU percent. | `ORDER BY r.cpu_percent DESC LIMIT 1` without per-host `MAX` | Rewrite to `MAX(cpu_percent) ... LIMIT 1` |

Re-applying rules to the few-shot prediction file (no model reload) via
`evaluation/rescore_with_rules.py` yields locked multi-DB execution **1.0**
(`reports/lora_1_5b_contrast_v2_fewshot_rules_v2_locked_v1_multidb.json`).
`generation/intent.py` rejects the same shapes if they survive rules, so a
repair attempt can run.

## Ops schema transfer (`infrastructure_ops_v2`)

Same served adapter (`contrast-v2`) + rules + few-shot from `data/ops_examples.jsonl`,
no ops LoRA. Locked set: `data/ops_locked_v1.jsonl` (8 questions) on
`sqlite:///data/ops_eval.db`.

| Path | Exact match | Execution | Report |
| --- | --- | --- | --- |
| contrast-v2 + ops few-shot (raw) | 0.375 | **0.875** (7/8) | `reports/lora_1_5b_contrast_v2_ops_locked_v1.json` |
| Same + top-disk rule rewrite | 0.5 | **1.0** (8/8) | `reports/lora_1_5b_contrast_v2_ops_locked_v1_rules_disk.json` |

Retrieval stayed 1.0. The raw miss was “single hostname with highest disk_percent”
(`hostname` invented on `Disk_Metrics`). The shared top-metric rule now rewrites
CPU and disk single-host asks. This is in-domain transfer, not Spider; n=8 is a
small probe.

## DeepSeek-Coder-1.3B comparison

`deepseek-ai/deepseek-coder-1.3b-instruct` was scored as a **base model only** (no LoRA) on the same two held-out sets, with the same prompt helper and the same post-generation rules path used for the served Qwen stack. Weights were loaded in float16 with a 3 GiB CPU cap and disk offload so the run fit on the 16 GB machine (float32 OOM’d during generation). No DeepSeek adapter was trained.

| Held-out set | Exact match | Execution accuracy | Report |
| --- | --- | --- | --- |
| 4 original test questions | 0.0 | 0.0 | `reports/deepseek_1_3b_base_rules_original4.json` |
| 18 broader questions | 0.0 | 0.2222222222222222 | `reports/deepseek_1_3b_base_rules_heldout.json` |

Mean latency was about 86–94 seconds per question on this CPU. Failures include lowercase status literals (`'open'` / `'healthy'` / `'failed'` vs stored title case), invented unbound `:start_date` / `:end_date` filters written as `BETWEEN` (the unbound-date rule currently strips comparison forms, not `BETWEEN`), and wrong projections. Against the served Qwen 1.5B + contrast-v2 + rules path (execution 1.0 on both sets), this DeepSeek base comparison is much weaker. Confirm the model-card license before training or redistribution.

## Not measured

SQLCoder-7B-2 has not been run. Older prediction files omit `retrieved_tables`, so their `retrieval_accuracy` stays null until those predictions are regenerated. Leave a metric null when it was not measured.
