"""Run schema retrieval, validation, and read-only execution against PostgreSQL.

The database URL comes from ``--database-url`` or ``DATABASE_URL``. This script
creates the sample monitoring tables when they are missing, then checks one
analytical query and one rejected write.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

from sqlalchemy import create_engine, inspect

from analytics_copilot.domain.seed import seed_database
from analytics_copilot.schema_retrieval.catalog import load_schema
from analytics_copilot.sql.execute import QueryExecutionError, execute_select
from analytics_copilot.sql.validate import validate_sql

FAILED_SQL = """
SELECT s.hostname, COUNT(*) AS failed_checks
FROM Servers s
JOIN Health_Checks h ON s.server_id = h.server_id
WHERE s.environment = 'Production'
  AND h.status = 'Failed'
  AND h.check_timestamp >= :start_date
  AND h.check_timestamp < :end_date
GROUP BY s.hostname
ORDER BY failed_checks DESC
"""

QUOTED_SQL = """
SELECT s.hostname, COUNT(*) AS failed_checks
FROM "Servers" s
JOIN "Health_Checks" h ON s.server_id = h.server_id
WHERE s.environment = 'Production'
  AND h.status = 'Failed'
  AND h.check_timestamp >= :start_date
  AND h.check_timestamp < :end_date
GROUP BY s.hostname
ORDER BY failed_checks DESC
"""


def ensure_seeded(database_url: str, now: datetime) -> None:
    """Create the sample tables when the Servers table is absent."""
    engine = create_engine(database_url)
    try:
        existing = set(inspect(engine).get_table_names())
        if "Servers" in existing or "servers" in existing:
            return
        seed_database(engine, now=now)
    finally:
        engine.dispose()


def _run(database_url: str, sql: str, parameters: dict[str, str]) -> tuple[list[list[object]] | None, str | None]:
    """Execute one statement and return rows or the driver error."""
    try:
        result = execute_select(database_url, sql, parameters, timeout_seconds=10)
    except QueryExecutionError as exc:
        return None, str(exc)
    return [list(row) for row in result.rows], None


def main() -> None:
    """Print a JSON report for the PostgreSQL checks."""
    parser = argparse.ArgumentParser(description="Check PostgreSQL read-only execution.")
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", ""))
    parser.add_argument("--now", default="2026-10-30T12:00:00")
    args = parser.parse_args()
    if not args.database_url.startswith("postgresql"):
        raise SystemExit("Set DATABASE_URL or --database-url to a postgresql URL.")
    clock = datetime.fromisoformat(args.now)
    ensure_seeded(args.database_url, clock)
    from analytics_copilot.sql.execute import create_readonly_engine

    engine = create_readonly_engine(args.database_url)
    try:
        schema = load_schema(engine)
    finally:
        engine.dispose()
    validation = validate_sql(FAILED_SQL, schema, dialect="postgres")
    quoted_validation = validate_sql(QUOTED_SQL, schema, dialect="postgres")
    parameters = {
        "start_date": "2026-10-01 00:00:00",
        "end_date": "2026-11-01 00:00:00",
    }
    rows, select_error = _run(args.database_url, FAILED_SQL, parameters)
    quoted_rows, quoted_error = _run(args.database_url, QUOTED_SQL, parameters)
    write_rejected = False
    write_error = None
    try:
        execute_select(args.database_url, 'DELETE FROM "Servers"', timeout_seconds=10)
    except QueryExecutionError as exc:
        write_rejected = True
        write_error = str(exc)
    report = {
        "tables": [table.name for table in schema.tables],
        "select_accepted": validation.accepted,
        "select_errors": list(validation.errors),
        "select_error": select_error,
        "rows": rows,
        "quoted_select_accepted": quoted_validation.accepted,
        "quoted_select_error": quoted_error,
        "quoted_rows": quoted_rows,
        "write_rejected": write_rejected,
        "write_error": write_error,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
