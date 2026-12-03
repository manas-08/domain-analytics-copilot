"""Locked set, multi-database, and cross-schema eval harness tests."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import Column, Integer, MetaData, Table, Text, create_engine

from analytics_copilot.domain.seed import write_sample_database
from analytics_copilot.evaluation.metrics import wilson_interval
from evaluation.prepare_spider_subset import prepare_subset
from evaluation.run_cross_schema_eval import score_cross_schema
from evaluation.run_eval import score_predictions_multidb
from evaluation.validate_examples import validate_examples

FIXED_NOW = datetime(2026, 10, 30, 12, 0, 0)
ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "data" / "infrastructure_locked_v1.jsonl"


def test_wilson_interval_bounds():
    interval = wilson_interval(18, 18)
    assert interval is not None
    assert 0.8 < interval["low"] < 1.0
    assert interval["high"] == 1.0 or interval["high"] > 0.99


def test_locked_gold_sql_runs_on_all_variants(tmp_path):
    urls = []
    for variant in ("default", "alt_a", "alt_b"):
        path = tmp_path / f"{variant}.db"
        url = f"sqlite:///{path.as_posix()}"
        write_sample_database(url, now=FIXED_NOW, variant=variant)
        urls.append(url)
    records = [
        json.loads(line)
        for line in LOCKED.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 24
    assert {record["category"] for record in records} >= {
        "filter",
        "aggregate",
        "join",
        "date",
        "negation",
        "top_n",
    }
    assert all(record["split"] == "locked" for record in records)
    report = validate_examples(records, urls, now=FIXED_NOW, dialect="sqlite")
    assert report["ok"] is True
    assert report["failures"] == []


def test_multidb_rejects_coincidental_match(tmp_path):
    urls = []
    for variant in ("default", "alt_a"):
        path = tmp_path / f"{variant}.db"
        url = f"sqlite:///{path.as_posix()}"
        write_sample_database(url, now=FIXED_NOW, variant=variant)
        urls.append(url)
    records = [
        {
            "question": "Production hostnames",
            "predicted_sql": "SELECT hostname FROM Servers WHERE server_id IN (1, 3)",
            "gold_sql": "SELECT hostname FROM Servers WHERE environment = 'Production'",
        }
    ]
    report = score_predictions_multidb(records, urls, dialect="sqlite")
    assert report["per_db_execution_accuracy"][urls[0]] == 1.0
    assert report["multi_db_execution_accuracy"] == 0.0
    assert report["examples_detail"][0]["multi_db_execution_match"] is False


def test_cross_schema_scorer_uses_per_example_database(tmp_path):
    first = tmp_path / "alpha.sqlite"
    second = tmp_path / "beta.sqlite"
    _write_tiny_db(first, "alpha", [("a1",), ("a2",)])
    _write_tiny_db(second, "beta", [("b1",)])
    predictions = [
        {
            "question": "alpha names",
            "predicted_sql": "SELECT name FROM Items ORDER BY name",
            "gold_sql": "SELECT name FROM Items ORDER BY name",
            "database_path": str(first),
            "schema_id": "tiny:alpha",
        },
        {
            "question": "beta names",
            "predicted_sql": "SELECT name FROM Items WHERE name = 'missing'",
            "gold_sql": "SELECT name FROM Items ORDER BY name",
            "database_path": str(second),
            "schema_id": "tiny:beta",
        },
    ]
    report = score_cross_schema(predictions)
    assert report["examples"] == 2
    assert report["schemas"] == 2
    assert report["execution_accuracy"] == 0.5


def test_prepare_spider_subset_samples_multiple_schemas(tmp_path):
    root = tmp_path / "spider"
    _write_fake_spider(root)
    records = prepare_subset(root, max_examples=5, max_per_schema=2, seed=13)
    assert len(records) == 4
    assert {record["db_id"] for record in records} == {"db_one", "db_two"}
    assert all(record["split"] == "cross_schema" for record in records)


def _write_tiny_db(path: Path, schema_name: str, rows: list[tuple[str]]) -> None:
    del schema_name
    metadata = MetaData()
    items = Table(
        "Items",
        metadata,
        Column("item_id", Integer, primary_key=True),
        Column("name", Text, nullable=False),
    )
    engine = create_engine(f"sqlite:///{path.as_posix()}")
    metadata.create_all(engine)
    with engine.begin() as connection:
        for index, (name,) in enumerate(rows, start=1):
            connection.execute(items.insert(), {"item_id": index, "name": name})
    engine.dispose()


def _write_fake_spider(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "dev.json").write_text(
        json.dumps(
            [
                {
                    "db_id": "db_one",
                    "question": "List names in one",
                    "query": "SELECT name FROM Items",
                },
                {
                    "db_id": "db_one",
                    "question": "Count items in one",
                    "query": "SELECT COUNT(*) FROM Items",
                },
                {
                    "db_id": "db_two",
                    "question": "List names in two",
                    "query": "SELECT name FROM Items",
                },
                {
                    "db_id": "db_two",
                    "question": "Count items in two",
                    "query": "SELECT COUNT(*) FROM Items",
                },
            ]
        ),
        encoding="utf-8",
    )
    for db_id in ("db_one", "db_two"):
        path = root / "database" / db_id / f"{db_id}.sqlite"
        path.parent.mkdir(parents=True)
        _write_tiny_db(path, db_id, [(f"{db_id}-row",)])
