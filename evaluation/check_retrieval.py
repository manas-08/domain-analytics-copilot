"""Score schema retrieval on the held-out monitoring questions.

Retrieval is separate from SQL generation. This script does not load a model.
A question passes when every table named by the gold SQL is in the retrieved
schema. The default limit is 2, one slot per table those queries join.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine

from analytics_copilot.domain.seed import seed_database
from analytics_copilot.evaluation.metrics import referenced_tables
from analytics_copilot.schema_retrieval.catalog import DatabaseSchema, load_schema
from analytics_copilot.schema_retrieval.retrieve import retrieve_relevant_schema

EXAMPLES = Path("data/infrastructure_examples.jsonl")
FIXED_NOW = datetime(2026, 10, 30, 12, 0, 0)


def score_retrieval(limit: int = 2) -> dict:
    """Score held-out questions against a freshly seeded monitoring schema.

    Args:
        limit: Maximum number of tables retrieval may return.

    Returns:
        A report with one entry per test question and the hit rate.
    """
    schema = _sample_schema()
    examples = []
    hits = 0
    for record in _test_records():
        gold_tables = referenced_tables(record["sql"], schema)
        retrieved = retrieve_relevant_schema(schema, record["question"], limit=limit)
        retrieved_tables = [table.name for table in retrieved.tables]
        missing = [
            name
            for name in gold_tables
            if name.lower() not in {item.lower() for item in retrieved_tables}
        ]
        covered = not missing
        hits += int(covered)
        examples.append(
            {
                "question": record["question"],
                "gold_tables": gold_tables,
                "retrieved_tables": retrieved_tables,
                "covered": covered,
                "missing_tables": missing,
            }
        )
    total = len(examples)
    return {
        "limit": limit,
        "questions": total,
        "hits": hits,
        "retrieval_accuracy": hits / total if total else None,
        "examples": examples,
    }


def _test_records() -> list[dict]:
    records = []
    for line in EXAMPLES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("split") == "test":
            records.append(record)
    return records


def _sample_schema() -> DatabaseSchema:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "retrieval.db"
        engine = create_engine(f"sqlite:///{path.as_posix()}")
        try:
            seed_database(engine, now=FIXED_NOW)
            return load_schema(engine)
        finally:
            engine.dispose()


def main() -> None:
    """Write the retrieval report as JSON."""
    parser = argparse.ArgumentParser(description="Score schema retrieval on held-out questions.")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/retrieval.json"),
    )
    args = parser.parse_args()
    report = score_retrieval(args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
