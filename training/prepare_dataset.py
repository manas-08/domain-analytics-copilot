"""Clean text-to-SQL examples and write instruction records.

Public Spider databases are not loaded here. Spider ships schemas as separate
files, so it needs its own loader. SQL Create Context is optional and is
downloaded only when ``--include-sql-create-context`` is set.

Fine-tuning reads the JSONL this script writes. It does not execute the SQL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine

from analytics_copilot.domain.seed import seed_database
from analytics_copilot.query.time_range import resolve_time_parameters
from analytics_copilot.schema_retrieval.catalog import load_schema, render_ddl
from analytics_copilot.sql.validate import is_read_only_sql, normalized_sql

INFRASTRUCTURE_SCHEMA_ID = "infrastructure_monitoring"


@dataclass(frozen=True)
class PrepareReport:
    """How many examples were kept or dropped."""

    kept: int
    dropped_invalid: int
    dropped_duplicate: int
    train: int
    validation: int
    test: int


def infrastructure_ddl(now=None) -> str:
    """Render the sample monitoring schema."""
    engine = create_engine("sqlite://")
    try:
        seed_database(engine, now=now)
        return render_ddl(load_schema(engine))
    finally:
        engine.dispose()


def prepare_records(
    records: list[dict],
    *,
    infrastructure_schema: str,
    dialect: str = "sqlite",
    test_ratio: float = 0.2,
    validation_ratio: float = 0.1,
    seed: int = 13,
    now: datetime | None = None,
) -> tuple[list[dict], PrepareReport]:
    """Normalize, drop unsafe rows, and assign schema-level splits.

    Args:
        records: Examples with ``question`` and ``sql``. Infrastructure rows
            use ``schema_id`` ``infrastructure_monitoring`` and receive
            ``infrastructure_schema``. Other rows must already include
            ``schema_ddl``. A row that already has ``split`` keeps it.
        infrastructure_schema: DDL for the monitoring domain.
        dialect: Dialect used to parse SQL.
        test_ratio: Share of unlabeled schema ids assigned to test.
        validation_ratio: Share of unlabeled schema ids assigned to validation.
        seed: Shuffle seed for schema-level splits.
        now: Clock used to bind phrases such as "this month".

    Returns:
        The kept records and a count report. Every example for one schema id
        stays in a single split, unless the input already set ``split``.
    """
    clock = now or datetime.now()
    prepared: list[dict] = []
    dropped_invalid = 0
    for record in records:
        cleaned = _clean_record(record, infrastructure_schema, dialect, clock)
        if cleaned is None:
            dropped_invalid += 1
            continue
        prepared.append(cleaned)
    unique, dropped_duplicate = _dedupe(prepared, dialect)
    assigned = assign_splits(
        unique,
        test_ratio=test_ratio,
        validation_ratio=validation_ratio,
        seed=seed,
    )
    counts = Counter(record["split"] for record in assigned)
    report = PrepareReport(
        kept=len(assigned),
        dropped_invalid=dropped_invalid,
        dropped_duplicate=dropped_duplicate,
        train=counts["train"],
        validation=counts["validation"],
        test=counts["test"],
    )
    return assigned, report


def assign_splits(
    records: list[dict],
    *,
    test_ratio: float,
    validation_ratio: float,
    seed: int,
) -> list[dict]:
    """Assign split labels without breaking a schema across splits.

    Records that already contain ``split`` are copied through unchanged.
    """
    labeled: list[dict] = []
    pending: dict[str, list[dict]] = {}
    for record in records:
        if record.get("split"):
            labeled.append(dict(record))
            continue
        pending.setdefault(record["schema_id"], []).append(record)
    schema_ids = sorted(pending)
    rng = random.Random(seed)
    rng.shuffle(schema_ids)
    test_count = int(round(len(schema_ids) * test_ratio))
    validation_count = int(round(len(schema_ids) * validation_ratio))
    test_ids = set(schema_ids[:test_count])
    validation_ids = set(schema_ids[test_count : test_count + validation_count])
    assigned = list(labeled)
    for schema_id, group in pending.items():
        if schema_id in test_ids:
            split = "test"
        elif schema_id in validation_ids:
            split = "validation"
        else:
            split = "train"
        for record in group:
            copied = dict(record)
            copied["split"] = split
            assigned.append(copied)
    return assigned


def schema_id_for_ddl(schema_ddl: str) -> str:
    """Return a stable id for one schema text."""
    return hashlib.sha256(schema_ddl.encode("utf-8")).hexdigest()[:16]


def load_sql_create_context(limit: int | None = None) -> list[dict]:
    """Download SQL Create Context and map it into the local record shape.

    The Hugging Face ``datasets`` package is imported here so the API install
    does not require it.
    """
    from datasets import load_dataset

    dataset = load_dataset("b-mc2/sql-create-context", split="train")
    records: list[dict] = []
    for row in dataset:
        question = row.get("question")
        sql = row.get("answer")
        schema_ddl = row.get("context")
        if not question or not sql or not schema_ddl:
            continue
        records.append(
            {
                "question": question,
                "sql": sql,
                "schema_ddl": schema_ddl,
                "schema_id": schema_id_for_ddl(schema_ddl),
            }
        )
        if limit is not None and len(records) >= limit:
            break
    return records


def main() -> None:
    """Write a JSONL training file and a small JSON report."""
    parser = argparse.ArgumentParser(description="Prepare text-to-SQL training records.")
    parser.add_argument(
        "--examples",
        default="data/infrastructure_examples.jsonl",
        help="Domain JSONL with question, sql, schema_id, and split.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/text2sql.jsonl",
    )
    parser.add_argument(
        "--include-sql-create-context",
        action="store_true",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    records = _read_jsonl(Path(args.examples))
    if args.include_sql_create_context:
        records.extend(load_sql_create_context(args.limit))
    prepared, report = prepare_records(
        records,
        infrastructure_schema=infrastructure_ddl(),
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in prepared:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    report_path = output.with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report.__dict__, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report.__dict__))


def _clean_record(
    record: dict,
    infrastructure_schema: str,
    dialect: str,
    now: datetime,
) -> dict | None:
    question = str(record.get("question", "")).strip()
    sql = str(record.get("sql", "")).strip()
    if not question or not sql or not is_read_only_sql(sql, dialect=dialect):
        return None
    schema_id = str(record.get("schema_id", "")).strip()
    schema_ddl = str(record.get("schema_ddl", "")).strip()
    if schema_id == INFRASTRUCTURE_SCHEMA_ID:
        schema_ddl = infrastructure_schema
    if not schema_id or not schema_ddl:
        return None
    cleaned = {
        "question": question,
        "sql": sql,
        "schema_ddl": schema_ddl,
        "schema_id": schema_id,
    }
    if record.get("split"):
        cleaned["split"] = record["split"]
    parameters = resolve_time_parameters(question, now)
    if parameters:
        cleaned["parameters"] = parameters
    return cleaned


def _dedupe(records: list[dict], dialect: str) -> tuple[list[dict], int]:
    seen: set[tuple[str, str, str]] = set()
    kept: list[dict] = []
    dropped = 0
    for record in records:
        normalized = normalized_sql(record["sql"], dialect=dialect) or record["sql"]
        question_key = " ".join(record["question"].lower().split())
        key = (record["schema_id"], question_key, normalized)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(record)
    return kept, dropped


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


if __name__ == "__main__":
    main()
