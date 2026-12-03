"""Score cross-schema predictions against each example's own SQLite database.

Prediction JSONL lines must include ``predicted_sql`` and either ``gold_sql``
or ``sql``, plus ``database_path`` (or ``database_url``). This script does not
load a model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analytics_copilot.evaluation.metrics import (
    ExampleScore,
    exact_match,
    execution_match,
    schema_is_correct,
    summarize,
    syntax_valid,
)
from analytics_copilot.schema_retrieval.catalog import load_schema
from analytics_copilot.sql.execute import QueryExecutionError, create_readonly_engine, execute_select
from analytics_copilot.sql.validate import validate_sql


def _database_url(record: dict) -> str:
    if record.get("database_url"):
        return str(record["database_url"])
    path = record.get("database_path")
    if not path:
        raise ValueError("Each record needs database_path or database_url.")
    return f"sqlite:///{Path(path).as_posix()}"


def score_cross_schema(records: list[dict], *, dialect: str = "sqlite") -> dict:
    """Score one prediction per record on that record's database."""
    scores: list[ExampleScore] = []
    details = []
    by_schema: dict[str, list[bool | None]] = {}
    for record in records:
        url = _database_url(record)
        predicted = record.get("predicted_sql", "")
        gold = record.get("gold_sql") or record.get("sql") or ""
        parameters = record.get("parameters") or {}
        engine = create_readonly_engine(url)
        try:
            schema = load_schema(engine)
        finally:
            engine.dispose()
        pred_validation = validate_sql(predicted, schema, dialect=dialect)
        gold_validation = validate_sql(gold, schema, dialect=dialect)
        errors = list(pred_validation.errors)
        predicted_rows = None
        success = False
        if pred_validation.accepted:
            try:
                predicted_rows = execute_select(
                    url,
                    pred_validation.sql or predicted,
                    parameters,
                ).rows
                success = True
            except QueryExecutionError as exc:
                errors.append(str(exc))
        match = None
        if gold_validation.accepted:
            if predicted_rows is None:
                match = False
            else:
                try:
                    gold_rows = execute_select(
                        url,
                        gold_validation.sql or gold,
                        parameters,
                    ).rows
                    match = execution_match(predicted_rows, gold_rows)
                except QueryExecutionError as exc:
                    errors.append(f"Gold query failed: {exc}")
                    match = None
        score = ExampleScore(
            syntax_valid=syntax_valid(predicted, dialect=dialect),
            schema_correct=schema_is_correct(predicted, schema, dialect=dialect),
            exact_match=exact_match(predicted, gold, dialect=dialect),
            execution_match=match,
            execution_success=success,
            errors=tuple(errors),
        )
        scores.append(score)
        schema_id = str(record.get("schema_id") or record.get("db_id") or "unknown")
        by_schema.setdefault(schema_id, []).append(match)
        details.append(
            {
                "question": record.get("question", ""),
                "schema_id": schema_id,
                "syntax_valid": score.syntax_valid,
                "schema_correct": score.schema_correct,
                "exact_match": score.exact_match,
                "execution_match": score.execution_match,
                "execution_success": score.execution_success,
                "errors": list(score.errors),
            }
        )
    report = summarize(scores)
    report["schemas"] = len(by_schema)
    report["per_schema_execution_accuracy"] = {
        schema_id: (
            sum(1 for flag in flags if flag) / sum(1 for flag in flags if flag is not None)
            if any(flag is not None for flag in flags)
            else None
        )
        for schema_id, flags in sorted(by_schema.items())
    }
    report["examples_detail"] = details
    return report


def main() -> None:
    """Write a cross-schema evaluation report."""
    parser = argparse.ArgumentParser(description="Score cross-schema predictions.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--dialect", default="sqlite")
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in Path(args.predictions).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = score_cross_schema(records, dialect=args.dialect)
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "examples_detail"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
