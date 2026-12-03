"""Second monitoring schema: deployments, service alerts, disk metrics.

Same domain (infrastructure ops) with extra tables so specialization can be
tested without leaving monitoring. Schema id: ``infrastructure_ops_v2``.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from sqlalchemy import Column, ForeignKey, Integer, MetaData, Table, Text, create_engine, event
from sqlalchemy.engine import Engine

from analytics_copilot.domain.seed import sqlite_file_path

metadata = MetaData()

servers = Table(
    "Servers",
    metadata,
    Column("server_id", Integer, primary_key=True),
    Column("hostname", Text, nullable=False),
    Column("environment", Text, nullable=False),
)

deployments = Table(
    "Deployments",
    metadata,
    Column("deployment_id", Integer, primary_key=True),
    Column("server_id", Integer, ForeignKey("Servers.server_id"), nullable=False),
    Column("service_name", Text, nullable=False),
    Column("version", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("deployed_at", Text, nullable=False),
)

service_alerts = Table(
    "Service_Alerts",
    metadata,
    Column("alert_id", Integer, primary_key=True),
    Column("server_id", Integer, ForeignKey("Servers.server_id"), nullable=False),
    Column("alert_type", Text, nullable=False),
    Column("severity", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("raised_at", Text, nullable=False),
)

disk_metrics = Table(
    "Disk_Metrics",
    metadata,
    Column("metric_id", Integer, primary_key=True),
    Column("server_id", Integer, ForeignKey("Servers.server_id"), nullable=False),
    Column("mount_path", Text, nullable=False),
    Column("disk_percent", Integer, nullable=False),
    Column("recorded_at", Text, nullable=False),
)


def seed_ops_database(engine: Engine, *, now: datetime | None = None) -> None:
    """Create ops tables and insert the sample rows."""
    clock = now or datetime.now()
    _enable_sqlite_foreign_keys(engine)
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(
            servers.insert(),
            [
                {"server_id": 1, "hostname": "ops-A", "environment": "Production"},
                {"server_id": 2, "hostname": "ops-B", "environment": "Staging"},
                {"server_id": 3, "hostname": "ops-C", "environment": "Production"},
                {"server_id": 4, "hostname": "ops-D", "environment": "Development"},
            ],
        )
        connection.execute(deployments.insert(), _deployments(clock))
        connection.execute(service_alerts.insert(), _alerts(clock))
        connection.execute(disk_metrics.insert(), _disk_metrics(clock))


def write_ops_database(database_url: str, *, now: datetime | None = None) -> None:
    """Create or replace the ops sample SQLite database."""
    path = sqlite_file_path(database_url)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
    engine = create_engine(database_url)
    try:
        seed_ops_database(engine, now=now)
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the ops monitoring sample DB.")
    parser.add_argument("--database-url", default="sqlite:///data/ops_monitoring.db")
    parser.add_argument("--now", default="2026-10-30T12:00:00")
    args = parser.parse_args()
    write_ops_database(args.database_url, now=datetime.fromisoformat(args.now))
    print(f"wrote {args.database_url}")


def _enable_sqlite_foreign_keys(engine: Engine) -> None:
    if engine.dialect.name != "sqlite":
        return

    @event.listens_for(engine, "connect")
    def _set_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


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


def _deployments(now: datetime) -> list[dict[str, object]]:
    rows = [
        (1, 1, "api", "1.4.0", "Succeeded", 0, 2),
        (2, 1, "worker", "1.2.1", "Succeeded", 0, 5),
        (3, 2, "api", "1.4.0", "Failed", 0, 6),
        (4, 3, "api", "1.3.9", "Succeeded", 0, 8),
        (5, 4, "api", "1.4.0", "Succeeded", 0, 10),
        (6, 3, "worker", "1.2.0", "RolledBack", -1, 20),
    ]
    return [
        {
            "deployment_id": deployment_id,
            "server_id": server_id,
            "service_name": service_name,
            "version": version,
            "status": status,
            "deployed_at": _timestamp(now, month_offset=month_offset, day=day, hour=11),
        }
        for deployment_id, server_id, service_name, version, status, month_offset, day in rows
    ]


def _alerts(now: datetime) -> list[dict[str, object]]:
    rows = [
        (1, 1, "DiskSpace", "High", "Open", 0, 3),
        (2, 2, "Latency", "Medium", "Open", 0, 4),
        (3, 3, "DiskSpace", "High", "Resolved", 0, 7),
        (4, 1, "ErrorRate", "Low", "Open", 0, 12),
        (5, 4, "Latency", "Low", "Resolved", -1, 9),
    ]
    return [
        {
            "alert_id": alert_id,
            "server_id": server_id,
            "alert_type": alert_type,
            "severity": severity,
            "status": status,
            "raised_at": _timestamp(now, month_offset=month_offset, day=day, hour=13),
        }
        for alert_id, server_id, alert_type, severity, status, month_offset, day in rows
    ]


def _disk_metrics(now: datetime) -> list[dict[str, object]]:
    rows = [
        (1, 1, "/", 92, 1),
        (2, 1, "/var", 71, 2),
        (3, 2, "/", 55, 1),
        (4, 3, "/", 88, 3),
        (5, 4, "/", 30, 4),
        (6, 3, "/var", 40, 5),
    ]
    return [
        {
            "metric_id": metric_id,
            "server_id": server_id,
            "mount_path": mount_path,
            "disk_percent": disk_percent,
            "recorded_at": _timestamp(now, month_offset=0, day=day, hour=8),
        }
        for metric_id, server_id, mount_path, disk_percent, day in rows
    ]


if __name__ == "__main__":
    main()
