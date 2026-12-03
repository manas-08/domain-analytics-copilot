"""Sample IT infrastructure monitoring tables and rows.

Dates are stored as ``YYYY-MM-DD HH:MM:SS`` text so filters can use plain
string comparison. Row timestamps are relative to the clock passed to
``seed_database``, which keeps "this month" questions meaningful whenever
the file is created.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from sqlalchemy import Column, ForeignKey, Integer, MetaData, Table, Text, create_engine, event
from sqlalchemy.engine import Engine

metadata = MetaData()

servers = Table(
    "Servers",
    metadata,
    Column("server_id", Integer, primary_key=True),
    Column("hostname", Text, nullable=False),
    Column("environment", Text, nullable=False),
)

health_checks = Table(
    "Health_Checks",
    metadata,
    Column("check_id", Integer, primary_key=True),
    Column("server_id", Integer, ForeignKey("Servers.server_id"), nullable=False),
    Column("status", Text, nullable=False),
    Column("response_time", Integer),
    Column("check_timestamp", Text, nullable=False),
)

incidents = Table(
    "Incidents",
    metadata,
    Column("incident_id", Integer, primary_key=True),
    Column("server_id", Integer, ForeignKey("Servers.server_id"), nullable=False),
    Column("severity", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("opened_at", Text, nullable=False),
)

resource_metrics = Table(
    "Resource_Metrics",
    metadata,
    Column("metric_id", Integer, primary_key=True),
    Column("server_id", Integer, ForeignKey("Servers.server_id"), nullable=False),
    Column("cpu_percent", Integer, nullable=False),
    Column("memory_percent", Integer, nullable=False),
    Column("recorded_at", Text, nullable=False),
)


def seed_database(
    engine: Engine,
    *,
    now: datetime | None = None,
    variant: str = "default",
) -> None:
    """Create the monitoring tables and insert the sample rows.

    Args:
        engine: Writable SQLAlchemy engine. The target database should be empty.
        now: Clock used for relative timestamps. Defaults to the current time.
        variant: Row distribution. ``default`` is the original sample.
            ``alt_a`` and ``alt_b`` keep the same schema and hostnames but
            change environments, metrics, and incidents so execution checks
            cannot pass by matching one fixed result set.

    The default sample is built so that, inside the month of ``now``:

    * server-A has 4 failed production health checks.
    * server-C has 1 failed production health check.
    * server-B has 3 failed checks but is in Development.
    * server-A has one extra failure in the previous month.
    * server-D has no incidents.
    """
    if variant not in {"default", "alt_a", "alt_b"}:
        raise ValueError(f"Unknown seed variant: {variant!r}")
    clock = now or datetime.now()
    _enable_sqlite_foreign_keys(engine)
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(servers.insert(), _servers(variant))
        connection.execute(health_checks.insert(), _health_checks(clock, variant))
        connection.execute(incidents.insert(), _incidents(clock, variant))
        connection.execute(resource_metrics.insert(), _resource_metrics(clock, variant))


def sqlite_file_path(database_url: str) -> Path | None:
    """Return the file path for a SQLite URL, if it has one."""
    from sqlalchemy.engine.url import make_url

    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        return None
    if not url.database or url.database == ":memory:":
        return None
    return Path(url.database)


def ensure_sample_database(
    database_url: str,
    *,
    now: datetime | None = None,
    variant: str = "default",
) -> None:
    """Create the sample SQLite database when the file does not exist yet.

    PostgreSQL URLs are left untouched. The sample domain is loaded only into
    a new SQLite file so a configured server database is never overwritten.
    """
    path = sqlite_file_path(database_url)
    if path is None or path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(database_url)
    try:
        seed_database(engine, now=now, variant=variant)
    finally:
        engine.dispose()


def write_sample_database(
    database_url: str,
    *,
    now: datetime | None = None,
    variant: str = "default",
) -> None:
    """Create or replace a SQLite sample database for the given variant."""
    path = sqlite_file_path(database_url)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
    engine = create_engine(database_url)
    try:
        seed_database(engine, now=now, variant=variant)
    finally:
        engine.dispose()


def main() -> None:
    """Seed the sample database from the command line."""
    parser = argparse.ArgumentParser(description="Create the sample monitoring database.")
    parser.add_argument(
        "--database-url",
        default="sqlite:///data/infrastructure.db",
    )
    parser.add_argument(
        "--variant",
        default="default",
        choices=("default", "alt_a", "alt_b"),
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete an existing SQLite file before loading the sample rows.",
    )
    args = parser.parse_args()
    if args.reset:
        write_sample_database(args.database_url, variant=args.variant)
        return
    ensure_sample_database(args.database_url, variant=args.variant)


def _enable_sqlite_foreign_keys(engine: Engine) -> None:
    if engine.dialect.name != "sqlite":
        return

    @event.listens_for(engine, "connect")
    def _set_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def _servers(variant: str) -> list[dict[str, object]]:
    if variant == "alt_a":
        return [
            {"server_id": 1, "hostname": "server-A", "environment": "Staging"},
            {"server_id": 2, "hostname": "server-B", "environment": "Production"},
            {"server_id": 3, "hostname": "server-C", "environment": "Development"},
            {"server_id": 4, "hostname": "server-D", "environment": "Production"},
        ]
    if variant == "alt_b":
        return [
            {"server_id": 1, "hostname": "server-A", "environment": "Development"},
            {"server_id": 2, "hostname": "server-B", "environment": "Staging"},
            {"server_id": 3, "hostname": "server-C", "environment": "Production"},
            {"server_id": 4, "hostname": "server-D", "environment": "Production"},
        ]
    return [
        {"server_id": 1, "hostname": "server-A", "environment": "Production"},
        {"server_id": 2, "hostname": "server-B", "environment": "Development"},
        {"server_id": 3, "hostname": "server-C", "environment": "Production"},
        {"server_id": 4, "hostname": "server-D", "environment": "Staging"},
    ]


def _health_checks(now: datetime, variant: str) -> list[dict[str, object]]:
    rows: list[tuple[int, int, str, int | None, int, int, int]]
    if variant == "alt_a":
        rows = [
            (1, 2, "Healthy", 140, 0, 1, 10),
            (2, 2, "Failed", None, 0, 2, 11),
            (3, 2, "Failed", None, 0, 4, 12),
            (4, 4, "Failed", None, 0, 10, 8),
            (5, 4, "Healthy", 80, 0, 20, 8),
            (6, 1, "Failed", None, -1, 15, 8),
            (7, 3, "Healthy", 60, 0, 5, 9),
            (8, 3, "Failed", None, 0, 6, 9),
            (9, 1, "Healthy", 110, 0, 7, 9),
            (10, 1, "Failed", None, 0, 8, 9),
            (11, 4, "Healthy", 220, 0, 9, 9),
            (12, 2, "Failed", None, 0, 11, 9),
            (13, 3, "Healthy", 40, 0, 12, 9),
        ]
    elif variant == "alt_b":
        rows = [
            (1, 3, "Healthy", 95, 0, 1, 10),
            (2, 3, "Failed", None, 0, 2, 11),
            (3, 4, "Failed", None, 0, 4, 12),
            (4, 4, "Failed", None, 0, 10, 8),
            (5, 4, "Failed", None, 0, 20, 8),
            (6, 1, "Failed", None, -1, 15, 8),
            (7, 1, "Healthy", 70, 0, 5, 9),
            (8, 2, "Failed", None, 0, 6, 9),
            (9, 2, "Healthy", 180, 0, 7, 9),
            (10, 1, "Failed", None, 0, 8, 9),
            (11, 3, "Healthy", 210, 0, 9, 9),
            (12, 3, "Failed", None, 0, 11, 9),
            (13, 2, "Healthy", 55, 0, 12, 9),
        ]
    else:
        rows = [
            (1, 1, "Healthy", 120, 0, 1, 10),
            (2, 1, "Failed", None, 0, 2, 11),
            (3, 1, "Failed", None, 0, 4, 12),
            (4, 1, "Failed", None, 0, 10, 8),
            (5, 1, "Failed", None, 0, 20, 8),
            (6, 1, "Failed", None, -1, 15, 8),
            (7, 2, "Healthy", 90, 0, 5, 9),
            (8, 2, "Failed", None, 0, 6, 9),
            (9, 2, "Failed", None, 0, 7, 9),
            (10, 2, "Failed", None, 0, 8, 9),
            (11, 3, "Healthy", 200, 0, 9, 9),
            (12, 3, "Failed", None, 0, 11, 9),
            (13, 4, "Healthy", 50, 0, 12, 9),
        ]
    return [
        {
            "check_id": check_id,
            "server_id": server_id,
            "status": status,
            "response_time": response_time,
            "check_timestamp": _timestamp(
                now, month_offset=month_offset, day=day, hour=hour
            ),
        }
        for check_id, server_id, status, response_time, month_offset, day, hour in rows
    ]


def _incidents(now: datetime, variant: str) -> list[dict[str, object]]:
    if variant == "alt_a":
        rows = [
            (1, 2, "High", "Open", 0, 1),
            (2, 1, "Low", "Resolved", -1, 3),
            (3, 4, "Medium", "Open", 0, 15),
            (4, 3, "Low", "Open", 0, 16),
        ]
    elif variant == "alt_b":
        rows = [
            (1, 4, "High", "Resolved", 0, 1),
            (2, 3, "Medium", "Open", 0, 3),
            (3, 1, "Low", "Open", 0, 15),
            (4, 2, "High", "Open", 0, 16),
        ]
    else:
        rows = [
            (1, 1, "High", "Open", 0, 1),
            (2, 2, "Low", "Resolved", -1, 3),
            (3, 3, "Medium", "Open", 0, 15),
            (4, 1, "Low", "Open", 0, 16),
        ]
    return [
        {
            "incident_id": incident_id,
            "server_id": server_id,
            "severity": severity,
            "status": status,
            "opened_at": _timestamp(now, month_offset=month_offset, day=day, hour=9),
        }
        for incident_id, server_id, severity, status, month_offset, day in rows
    ]


def _resource_metrics(now: datetime, variant: str) -> list[dict[str, object]]:
    if variant == "alt_a":
        rows = [
            (1, 2, 85, 40, 1),
            (2, 2, 45, 35, 2),
            (3, 1, 15, 55, 1),
            (4, 4, 92, 88, 3),
            (5, 3, 25, 20, 4),
        ]
    elif variant == "alt_b":
        rows = [
            (1, 3, 40, 25, 1),
            (2, 4, 75, 65, 2),
            (3, 1, 95, 90, 1),
            (4, 2, 30, 45, 3),
            (5, 4, 12, 18, 4),
        ]
    else:
        rows = [
            (1, 1, 80, 70, 1),
            (2, 1, 55, 60, 2),
            (3, 2, 20, 30, 1),
            (4, 3, 90, 85, 3),
            (5, 4, 10, 15, 4),
        ]
    return [
        {
            "metric_id": metric_id,
            "server_id": server_id,
            "cpu_percent": cpu_percent,
            "memory_percent": memory_percent,
            "recorded_at": _timestamp(now, month_offset=0, day=day, hour=8),
        }
        for metric_id, server_id, cpu_percent, memory_percent, day in rows
    ]


def _timestamp(now: datetime, *, month_offset: int, day: int, hour: int) -> str:
    month_index = now.month - 1 + month_offset
    year = now.year + month_index // 12
    month = month_index % 12 + 1
    stamp = now.replace(
        year=year,
        month=month,
        day=day,
        hour=hour,
        minute=0,
        second=0,
        microsecond=0,
    )
    return stamp.strftime("%Y-%m-%d %H:%M:%S")


if __name__ == "__main__":
    main()
