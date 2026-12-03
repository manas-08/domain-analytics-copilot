"""Generate SQL for held-out questions with the same path the API uses.

This script loads a model. It does not score the SQL. Pass the output to
``evaluation/run_eval.py`` so generation and scoring stay separate.

Uses schema example values and one repair attempt via ``answer_question``.
The database is reseeded to ``--now`` so "this month" matches the sample rows.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from analytics_copilot.config import dialect_name
from analytics_copilot.domain.seed import ensure_sample_database, sqlite_file_path
from analytics_copilot.domain.seed_ops import write_ops_database
from analytics_copilot.generation.fewshot import FewShotStore
from analytics_copilot.generation.hf import HuggingFaceSqlGenerator
from analytics_copilot.generation.prompt import SqlGenerator
from analytics_copilot.pipeline import ExecutionLimits, answer_question
from analytics_copilot.query.time_range import resolve_time_parameters


def predict_questions(
    records: list[dict],
    database_url: str,
    generator: SqlGenerator,
    *,
    now: datetime,
    schema_table_limit: int = 4,
    repair_attempts: int = 1,
    sample_value_limit: int = 8,
    few_shot_store: FewShotStore | None = None,
    few_shot_limit: int = 3,
    schema_id: str | None = None,
) -> list[dict]:
    """Ask ``generator`` for one SQL statement per record.

    Args:
        records: Questions and gold SQL.
        database_url: Database whose schema is retrieved and used for repair.
        generator: Base model or a LoRA adapter wrapped by the same generator.
        now: Clock for phrases such as "this month".
        schema_table_limit: Maximum tables placed in the prompt.
        repair_attempts: One-shot repair budget (same as the API path).
        sample_value_limit: Distinct example values per text column.

    Returns:
        Prediction rows for the evaluation harness, including bind parameters
        and inference latency in milliseconds.
    """
    limits = ExecutionLimits(
        schema_table_limit=schema_table_limit,
        repair_attempts=repair_attempts,
        sample_value_limit=sample_value_limit,
        few_shot_limit=few_shot_limit,
    )
    dialect = dialect_name(database_url)
    predictions = []
    for record in records:
        question = record["question"]
        started = time.perf_counter()
        response = answer_question(
            database_url,
            question,
            generator,
            dialect=dialect,
            limits=limits,
            now=now,
            few_shot_store=few_shot_store,
            schema_id=schema_id or record.get("schema_id"),
        )
        latency_ms = (time.perf_counter() - started) * 1000
        parameters = resolve_time_parameters(question, now)
        predictions.append(
            {
                "question": question,
                "predicted_sql": response.sql or "",
                "gold_sql": record["sql"],
                "parameters": parameters,
                "latency_ms": round(latency_ms, 1),
                "retrieved_tables": list(response.retrieved_tables),
                "status": response.status,
                "repaired": response.repaired,
                "few_shot_count": response.few_shot_count,
                "errors": list(response.errors),
                "split": record.get("split", ""),
            }
        )
    return predictions


def main() -> None:
    """Write a predictions JSONL file for one model."""
    parser = argparse.ArgumentParser(description="Generate SQL for held-out questions.")
    parser.add_argument("--examples", default="data/infrastructure_examples.jsonl")
    parser.add_argument("--split", default="test")
    parser.add_argument("--database-url", default="sqlite:///data/eval.db")
    parser.add_argument(
        "--seed",
        choices=("infrastructure", "ops"),
        default="infrastructure",
        help="Which sample schema to materialize before generation.",
    )
    parser.add_argument("--now", default="2026-10-30T12:00:00")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--offload-dir", default=None)
    parser.add_argument("--cpu-memory-limit", default="3GiB")
    parser.add_argument(
        "--torch-dtype",
        default="float32",
        choices=("float32", "float16", "bfloat16"),
    )
    parser.add_argument("--repair-attempts", type=int, default=1)
    parser.add_argument("--sample-value-limit", type=int, default=8)
    parser.add_argument(
        "--few-shot-examples",
        default="data/infrastructure_examples.jsonl",
        help="JSONL pool for few-shot prompts. Locked/test splits are excluded.",
    )
    parser.add_argument("--few-shot-limit", type=int, default=3)
    parser.add_argument(
        "--schema-id",
        default=None,
        help="Prefer few-shot examples with this schema_id. Default: per-record.",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    clock = datetime.fromisoformat(args.now)
    path = sqlite_file_path(args.database_url)
    if path is not None and path.exists():
        path.unlink()
    if args.seed == "ops":
        write_ops_database(args.database_url, now=clock)
    else:
        ensure_sample_database(args.database_url, now=clock)
    records = [
        json.loads(line)
        for line in Path(args.examples).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [record for record in records if record.get("split") == args.split]
    if not selected:
        raise SystemExit(f"No examples with split {args.split!r}.")
    generator = HuggingFaceSqlGenerator(
        args.model,
        args.adapter,
        offload_dir=args.offload_dir,
        cpu_memory_limit=args.cpu_memory_limit,
        torch_dtype=args.torch_dtype,
    )
    few_shot_store = None
    if args.few_shot_limit > 0 and args.few_shot_examples:
        few_shot_store = FewShotStore.from_jsonl(
            args.few_shot_examples,
            allowed_splits={"train", "validation"},
        )
    predictions = predict_questions(
        selected,
        args.database_url,
        generator,
        now=clock,
        repair_attempts=args.repair_attempts,
        sample_value_limit=args.sample_value_limit,
        few_shot_store=few_shot_store,
        few_shot_limit=args.few_shot_limit,
        schema_id=args.schema_id,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")
    print(f"wrote {len(predictions)} predictions to {destination}")


if __name__ == "__main__":
    main()
