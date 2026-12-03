"""Generate SQL for a cross-schema JSONL using each row's own database.

Uses schema example values, few-shot verified examples, and one repair attempt
via ``answer_question``. Does not score. Pass the output to
``evaluation/run_cross_schema_eval.py``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from analytics_copilot.config import dialect_name
from analytics_copilot.generation.fewshot import FewShotExample, FewShotStore
from analytics_copilot.generation.hf import HuggingFaceSqlGenerator
from analytics_copilot.pipeline import ExecutionLimits, answer_question


def _database_url(record: dict) -> str:
    if record.get("database_url"):
        return str(record["database_url"])
    path = record.get("database_path")
    if not path:
        raise ValueError("Each record needs database_path or database_url.")
    return f"sqlite:///{Path(path).as_posix()}"


def _cross_schema_store(records: list[dict]) -> FewShotStore:
    """Build a few-shot pool from the same subset, excluding nothing yet.

    Per-question retrieval excludes the current question text.
    """
    examples = [
        FewShotExample(
            question=str(record["question"]),
            sql=str(record.get("sql") or record.get("gold_sql") or ""),
            schema_id=str(record.get("schema_id") or record.get("db_id") or ""),
        )
        for record in records
        if record.get("question") and (record.get("sql") or record.get("gold_sql"))
    ]
    return FewShotStore(examples)


def main() -> None:
    """Write predictions for a Spider-style subset."""
    parser = argparse.ArgumentParser(description="Generate SQL across schemas.")
    parser.add_argument("--examples", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--offload-dir", default=None)
    parser.add_argument("--cpu-memory-limit", default="3GiB")
    parser.add_argument(
        "--torch-dtype",
        default="float32",
        choices=("float32", "float16", "bfloat16"),
    )
    parser.add_argument("--schema-table-limit", type=int, default=4)
    parser.add_argument("--repair-attempts", type=int, default=1)
    parser.add_argument("--sample-value-limit", type=int, default=8)
    parser.add_argument("--few-shot-limit", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in Path(args.examples).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise SystemExit("No examples found.")
    generator = HuggingFaceSqlGenerator(
        args.model,
        args.adapter,
        offload_dir=args.offload_dir,
        cpu_memory_limit=args.cpu_memory_limit,
        torch_dtype=args.torch_dtype,
    )
    few_shot_store = _cross_schema_store(records) if args.few_shot_limit > 0 else None
    limits = ExecutionLimits(
        schema_table_limit=args.schema_table_limit,
        repair_attempts=args.repair_attempts,
        sample_value_limit=args.sample_value_limit,
        few_shot_limit=args.few_shot_limit,
    )
    predictions = []
    for record in records:
        url = _database_url(record)
        question = record["question"]
        started = time.perf_counter()
        response = answer_question(
            url,
            question,
            generator,
            dialect=dialect_name(url),
            limits=limits,
            few_shot_store=few_shot_store,
            schema_id=str(record.get("schema_id") or record.get("db_id") or "") or None,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        predictions.append(
            {
                "question": question,
                "predicted_sql": response.sql or "",
                "gold_sql": record.get("sql") or record.get("gold_sql") or "",
                "parameters": {},
                "latency_ms": round(latency_ms, 1),
                "retrieved_tables": list(response.retrieved_tables),
                "status": response.status,
                "repaired": response.repaired,
                "few_shot_count": response.few_shot_count,
                "errors": list(response.errors),
                "schema_id": record.get("schema_id", ""),
                "db_id": record.get("db_id", ""),
                "database_path": record.get("database_path"),
                "database_url": record.get("database_url"),
                "split": record.get("split", "cross_schema"),
            }
        )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")
    print(f"wrote {len(predictions)} predictions to {destination}")


if __name__ == "__main__":
    main()
