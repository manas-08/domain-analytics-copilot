"""Score a JSONL file of predicted SQL against gold SQL.

The file does not load a model. Each line looks like:

    {"question": "...", "predicted_sql": "...", "gold_sql": "..."}

Optional ``latency_ms`` is averaged when present. That field is inference
time supplied by a model runner. This script measures execution separately
and does not invent latency or memory numbers.

Optional ``retrieved_tables`` scores retrieval coverage against the gold
SQL. Without that field, ``retrieval_accuracy`` stays null so a generation
miss is not counted as a retrieval miss.

Pass ``--database-url`` more than once to require an execution match on every
seeded database (multi-database check).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analytics_copilot.config import dialect_name
from analytics_copilot.evaluation.metrics import (
    ExampleScore,
    exact_match,
    execution_match,
    referenced_tables,
    retrieval_covers,
    schema_is_correct,
    summarize,
    syntax_valid,
    wilson_interval,
)
from analytics_copilot.schema_retrieval.catalog import load_schema
from analytics_copilot.sql.execute import QueryExecutionError, create_readonly_engine, execute_select
from analytics_copilot.sql.validate import validate_sql


def score_predictions(
    records: list[dict],
    database_url: str,
    *,
    dialect: str,
    timeout_seconds: float = 5.0,
    max_rows: int = 200,
) -> dict:
    """Score predictions against one database.

    Args:
        records: Predicted and gold SQL for each question.
        database_url: Database used for execution accuracy.
        dialect: sqlglot dialect.
        timeout_seconds: Per-statement execution timeout.
        max_rows: Row cap passed to the executor.

    Returns:
        A report with rates and one entry per example.
    """
    engine = create_readonly_engine(database_url)
    try:
        schema = load_schema(engine)
    finally:
        engine.dispose()
    scores: list[ExampleScore] = []
    details = []
    for record in records:
        predicted = record.get("predicted_sql", "")
        gold = record.get("gold_sql", "")
        parameters = record.get("parameters") or {}
        pred_validation = validate_sql(predicted, schema, dialect=dialect)
        gold_validation = validate_sql(gold, schema, dialect=dialect)
        errors = list(pred_validation.errors)
        predicted_rows = None
        success = False
        if pred_validation.accepted:
            try:
                predicted_rows = execute_select(
                    database_url,
                    pred_validation.sql or predicted,
                    parameters,
                    timeout_seconds=timeout_seconds,
                    max_rows=max_rows,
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
                        database_url,
                        gold_validation.sql or gold,
                        parameters,
                        timeout_seconds=timeout_seconds,
                        max_rows=max_rows,
                    ).rows
                    match = execution_match(predicted_rows, gold_rows)
                except QueryExecutionError as exc:
                    errors.append(f"Gold query failed: {exc}")
                    match = None
        retrieved = record.get("retrieved_tables")
        covered = None
        gold_tables = referenced_tables(gold, schema, dialect=dialect)
        missing_tables: list[str] = []
        if isinstance(retrieved, list):
            covered = retrieval_covers(retrieved, gold, schema, dialect=dialect)
            retrieved_lower = {name.lower() for name in retrieved if isinstance(name, str)}
            missing_tables = [
                name for name in gold_tables if name.lower() not in retrieved_lower
            ]
        score = ExampleScore(
            syntax_valid=syntax_valid(predicted, dialect=dialect),
            schema_correct=schema_is_correct(predicted, schema, dialect=dialect),
            exact_match=exact_match(predicted, gold, dialect=dialect),
            execution_match=match,
            execution_success=success,
            retrieval_covered=covered,
            errors=tuple(errors),
        )
        scores.append(score)
        detail = {
            "question": record.get("question", ""),
            "syntax_valid": score.syntax_valid,
            "schema_correct": score.schema_correct,
            "exact_match": score.exact_match,
            "execution_match": score.execution_match,
            "execution_success": score.execution_success,
            "retrieval_covered": score.retrieval_covered,
            "errors": list(score.errors),
        }
        if isinstance(retrieved, list):
            detail["retrieved_tables"] = retrieved
            detail["gold_tables"] = gold_tables
            detail["missing_tables"] = missing_tables
        details.append(detail)
    report = summarize(scores)
    latencies = [
        record["latency_ms"] for record in records if isinstance(record.get("latency_ms"), (int, float))
    ]
    report["mean_inference_latency_ms"] = (
        sum(latencies) / len(latencies) if latencies else None
    )
    report["examples_detail"] = details
    return report


def score_predictions_multidb(
    records: list[dict],
    database_urls: list[str],
    *,
    dialect: str,
    timeout_seconds: float = 5.0,
    max_rows: int = 200,
) -> dict:
    """Require an execution match on every database URL.

    Exact match, syntax, schema, and retrieval use the first database's
    catalog. Execution accuracy is the share of examples that match gold on
    all databases where gold can run.
    """
    if not database_urls:
        raise ValueError("At least one database URL is required.")
    primary = score_predictions(
        records,
        database_urls[0],
        dialect=dialect,
        timeout_seconds=timeout_seconds,
        max_rows=max_rows,
    )
    if len(database_urls) == 1:
        primary["database_urls"] = database_urls
        primary["multi_db_execution_accuracy"] = primary["execution_accuracy"]
        return primary

    per_db = {database_urls[0]: primary}
    for url in database_urls[1:]:
        per_db[url] = score_predictions(
            records,
            url,
            dialect=dialect,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
        )

    combined_details = []
    comparable = 0
    multi_hits = 0
    for index, record in enumerate(records):
        detail = dict(primary["examples_detail"][index])
        matches: list[bool | None] = []
        for url in database_urls:
            matches.append(per_db[url]["examples_detail"][index]["execution_match"])
        detail["execution_match_by_db"] = {
            url: match for url, match in zip(database_urls, matches, strict=True)
        }
        if any(match is None for match in matches):
            detail["multi_db_execution_match"] = None
        else:
            comparable += 1
            all_match = all(matches)
            detail["multi_db_execution_match"] = all_match
            if all_match:
                multi_hits += 1
            detail["execution_match"] = all_match
        combined_details.append(detail)

    multi_accuracy = multi_hits / comparable if comparable else None
    report = {
        key: value
        for key, value in primary.items()
        if key != "examples_detail"
    }
    report["database_urls"] = database_urls
    report["per_db_execution_accuracy"] = {
        url: per_db[url]["execution_accuracy"] for url in database_urls
    }
    report["multi_db_execution_accuracy"] = multi_accuracy
    report["multi_db_executed_examples"] = comparable
    report["execution_accuracy"] = multi_accuracy
    report["executed_examples"] = comparable
    report["execution_accuracy_ci95"] = (
        wilson_interval(multi_hits, comparable) if comparable else None
    )
    report["examples_detail"] = combined_details
    return report


def main() -> None:
    """Write a JSON evaluation report."""
    parser = argparse.ArgumentParser(description="Score predicted SQL against gold SQL.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument(
        "--database-url",
        action="append",
        dest="database_urls",
        required=True,
        help="Database URL. Pass repeatedly for a multi-database check.",
    )
    parser.add_argument("--dialect", default=None)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    records = []
    for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    dialect = args.dialect or dialect_name(args.database_urls[0])
    report = score_predictions_multidb(
        records,
        args.database_urls,
        dialect=dialect,
    )
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "examples_detail"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
