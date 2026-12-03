"""Second monitoring schema (ops) seed and locked gold validation."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from analytics_copilot.domain.seed_ops import write_ops_database
from analytics_copilot.schema_retrieval.catalog import load_schema
from analytics_copilot.sql.execute import create_readonly_engine
from evaluation.validate_examples import validate_examples

FIXED_NOW = datetime(2026, 10, 30, 12, 0, 0)
ROOT = Path(__file__).resolve().parents[1]
OPS_LOCKED = ROOT / "data" / "ops_locked_v1.jsonl"


def test_ops_schema_has_extra_tables(tmp_path):
    path = tmp_path / "ops.db"
    url = f"sqlite:///{path.as_posix()}"
    write_ops_database(url, now=FIXED_NOW)
    engine = create_readonly_engine(url)
    try:
        schema = load_schema(engine)
    finally:
        engine.dispose()
    names = {table.name for table in schema.tables}
    assert names == {"Servers", "Deployments", "Service_Alerts", "Disk_Metrics"}


def test_ops_locked_gold_sql_runs(tmp_path):
    path = tmp_path / "ops.db"
    url = f"sqlite:///{path.as_posix()}"
    write_ops_database(url, now=FIXED_NOW)
    records = [
        json.loads(line)
        for line in OPS_LOCKED.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 8
    assert all(record["split"] == "locked" for record in records)
    assert all(record["schema_id"] == "infrastructure_ops_v2" for record in records)
    report = validate_examples(records, [url], now=FIXED_NOW, dialect="sqlite")
    assert report["ok"] is True
    assert report["failures"] == []
