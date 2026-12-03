"""Validate gold SQL in an examples JSONL against one or more databases.

Does not load a model. Use this to lock a test set: every gold statement must
parse, pass schema checks, and execute on each seeded variant.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from analytics_copilot.config import dialect_name
from analytics_copilot.query.time_range import resolve_time_parameters
from analytics_copilot.schema_retrieval.catalog import load_schema
from analytics_copilot.sql.execute import QueryExecutionError, create_readonly_engine, execute_select
from analytics_copilot.sql.validate import validate_sql


def validate_examples(
    records: list[dict],
    database_urls: list[str],
    *,
    now: datetime,
    dialect: str,
) -> dict:
    """Return a report of gold SQL that fails validation or execution."""
    failures = []
    for record in records:
        question = record.get("question", "")
        sql = record.get("sql") or record.get("gold_sql") or ""
        parameters = record.get("parameters")
        if parameters is None:
            parameters = resolve_time_parameters(question, now)
        for url in database_urls:
            engine = create_readonly_engine(url)
            try:
                schema = load_schema(engine)
            finally:
                engine.dispose()
            validation = validate_sql(sql, schema, dialect=dialect)
            if not validation.accepted:
                failures.append(
                    {
                        "question": question,
                        "database_url": url,
                        "errors": list(validation.errors),
                    }
                )
                continue
            try:
                execute_select(url, validation.sql or sql, parameters)
            except QueryExecutionError as exc:
                failures.append(
                    {
                        "question": question,
                        "database_url": url,
                        "errors": [str(exc)],
                    }
                )
    return {
        "examples": len(records),
        "databases": len(database_urls),
        "failures": failures,
        "ok": not failures,
    }


def main() -> None:
    """Validate an examples file and exit non-zero on failure."""
    parser = argparse.ArgumentParser(description="Validate gold SQL examples.")
    parser.add_argument("--examples", required=True)
    parser.add_argument(
        "--database-url",
        action="append",
        dest="database_urls",
        required=True,
    )
    parser.add_argument("--now", default="2026-10-30T12:00:00")
    parser.add_argument("--dialect", default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in Path(args.examples).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dialect = args.dialect or dialect_name(args.database_urls[0])
    report = validate_examples(
        records,
        args.database_urls,
        now=datetime.fromisoformat(args.now),
        dialect=dialect,
    )
    if args.report:
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("examples", "databases", "ok", "failures")}, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
