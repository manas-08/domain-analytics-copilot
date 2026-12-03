"""Dataset cleaning keeps schemas from leaking across splits."""

import json
from datetime import datetime
from pathlib import Path

from training.prepare_dataset import infrastructure_ddl, prepare_records

HELD_OUT_QUESTIONS = (
    "Which servers have at least one open incident?",
    "What is the slowest healthy check in each environment?",
    "How many failed health checks did each production server have this month?",
    "Which servers had memory percent above 50 this month?",
)


def test_infrastructure_prompt_includes_the_monitoring_tables():
    ddl = infrastructure_ddl()
    assert "CREATE TABLE Servers" in ddl
    assert "CREATE TABLE Health_Checks" in ddl


def test_prepare_drops_writes_and_duplicates_and_keeps_labeled_splits():
    ddl = infrastructure_ddl()
    records = [
        {
            "question": "Which hostnames are in the Development environment?",
            "sql": "SELECT hostname FROM Servers WHERE environment = 'Development'",
            "schema_id": "infrastructure_monitoring",
            "split": "train",
        },
        {
            "question": "Which hostnames are in the Development environment?",
            "sql": "select hostname from Servers where environment = 'Development'",
            "schema_id": "infrastructure_monitoring",
            "split": "train",
        },
        {
            "question": "Delete every server",
            "sql": "DELETE FROM Servers",
            "schema_id": "infrastructure_monitoring",
            "split": "train",
        },
    ]
    for index in range(10):
        records.append(
            {
                "question": f"Count rows in t{index}",
                "sql": "SELECT 1",
                "schema_ddl": f"CREATE TABLE t{index} (id INT);",
                "schema_id": f"schema-{index}",
            }
        )
    prepared, report = prepare_records(records, infrastructure_schema=ddl, seed=13)
    assert report.dropped_invalid == 1
    assert report.dropped_duplicate == 1
    assert report.kept == 11

    monitoring = [
        record for record in prepared if record["schema_id"] == "infrastructure_monitoring"
    ]
    assert len(monitoring) == 1
    assert monitoring[0]["split"] == "train"
    assert "CREATE TABLE Servers" in monitoring[0]["schema_ddl"]

    by_schema: dict[str, set[str]] = {}
    for record in prepared:
        by_schema.setdefault(record["schema_id"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in by_schema.values())
    public_splits = {
        record["split"]
        for record in prepared
        if record["schema_id"] != "infrastructure_monitoring"
    }
    assert public_splits == {"train", "validation", "test"}


def test_this_month_examples_store_resolved_parameters():
    ddl = infrastructure_ddl()
    records = [
        {
            "question": "How many failed health checks occurred this month?",
            "sql": (
                "SELECT COUNT(*) AS failed_checks FROM Health_Checks "
                "WHERE status = 'Failed' AND check_timestamp >= :start_date "
                "AND check_timestamp < :end_date"
            ),
            "schema_id": "infrastructure_monitoring",
            "split": "train",
        }
    ]
    prepared, _report = prepare_records(
        records,
        infrastructure_schema=ddl,
        now=datetime(2026, 10, 30, 12, 0, 0),
    )
    assert prepared[0]["parameters"] == {
        "start_date": "2026-10-01 00:00:00",
        "end_date": "2026-11-01 00:00:00",
    }


def test_second_held_out_questions_stay_out_of_training():
    training = {
        json.loads(line)["question"]
        for line in Path("data/infrastructure_examples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    held_out = [
        json.loads(line)["question"]
        for line in Path("data/infrastructure_heldout_v2.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(held_out) >= 16
    assert len(held_out) == len(set(held_out))
    assert training.isdisjoint(held_out)


def test_held_out_questions_stay_out_of_training():
    records = [
        json.loads(line)
        for line in Path("data/infrastructure_examples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_questions = {record["question"] for record in records if record["split"] == "train"}
    for question in HELD_OUT_QUESTIONS:
        assert question not in train_questions
        matches = [
            record for record in records if record["question"] == question and record["split"] == "test"
        ]
        assert len(matches) == 1
