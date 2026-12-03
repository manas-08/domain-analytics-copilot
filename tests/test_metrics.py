"""Metric definitions, without loading a model."""

from analytics_copilot.evaluation.metrics import (
    exact_match,
    execution_match,
    referenced_tables,
    retrieval_covers,
    summarize,
)
from analytics_copilot.schema_retrieval.catalog import load_schema
from analytics_copilot.sql.execute import create_readonly_engine, execute_select
from analytics_copilot.sql.validate import schema_error_messages
from evaluation.run_eval import score_predictions


def test_exact_match_ignores_formatting():
    assert exact_match(
        "SELECT hostname FROM Servers WHERE environment = 'Production'",
        "select hostname from Servers where environment = 'Production'",
    )
    assert not exact_match(
        "SELECT hostname FROM Servers WHERE environment = 'Production'",
        "SELECT hostname FROM Servers WHERE environment = 'Development'",
    )


def test_execution_match_ignores_row_order():
    assert execution_match(
        [("server-A", 4), ("server-C", 1)],
        [("server-C", 1), ("server-A", 4)],
    )
    assert not execution_match([("server-A", 4)], [("server-A", 1)])


def test_schema_metric_is_separate_from_the_read_only_policy(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    engine.dispose()
    assert schema_error_messages("DROP TABLE Servers", schema) == ()
    assert schema_error_messages("SELECT missing FROM Servers", schema)


def test_different_sql_can_share_an_execution_result(database_url):
    by_environment = "SELECT hostname FROM Servers WHERE environment = 'Production'"
    by_id = "SELECT hostname FROM Servers WHERE server_id IN (1, 3)"
    first = execute_select(database_url, by_environment)
    second = execute_select(database_url, by_id)
    assert not exact_match(by_environment, by_id)
    assert execution_match(first.rows, second.rows)
    assert {row[0] for row in first.rows} == {"server-A", "server-C"}


def test_retrieval_covers_gold_tables_only(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    engine.dispose()
    gold = (
        "SELECT s.hostname FROM Servers s "
        "JOIN Health_Checks h ON s.server_id = h.server_id"
    )
    assert referenced_tables(gold, schema) == ["Servers", "Health_Checks"]
    assert retrieval_covers(["Health_Checks", "Servers"], gold, schema)
    assert not retrieval_covers(["Health_Checks", "Incidents"], gold, schema)


def test_summary_rates_and_eval_harness(database_url):
    scores = summarize([])
    assert scores["examples"] == 0
    assert scores["execution_accuracy"] is None
    assert scores["retrieval_accuracy"] is None

    report = score_predictions(
        [
            {
                "question": "Production hostnames",
                "predicted_sql": "SELECT hostname FROM Servers WHERE environment = 'Production'",
                "gold_sql": "SELECT hostname FROM Servers WHERE server_id IN (1, 3)",
                "latency_ms": 10,
                "retrieved_tables": ["Servers"],
            },
            {
                "question": "Development hostnames",
                "predicted_sql": "SELECT hostname FROM Servers WHERE environment = 'Development'",
                "gold_sql": "SELECT hostname FROM Servers WHERE environment = 'Production'",
                "latency_ms": 30,
                "retrieved_tables": ["Incidents"],
            },
            {
                "question": "Open incidents",
                "predicted_sql": "SELECT hostname FROM Servers",
                "gold_sql": "SELECT hostname FROM Servers",
                "latency_ms": 20,
            },
        ],
        database_url,
        dialect="sqlite",
    )
    assert report["examples"] == 3
    assert report["execution_accuracy"] == 2 / 3
    assert report["exact_match_accuracy"] == 1 / 3
    assert report["mean_inference_latency_ms"] == 20
    assert report["syntax_validity"] == 1.0
    assert report["retrieval_accuracy"] == 0.5
    assert report["retrieval_examples"] == 2
    assert report["examples_detail"][0]["retrieval_covered"] is True
    assert report["examples_detail"][1]["retrieval_covered"] is False
    assert report["examples_detail"][1]["missing_tables"] == ["Servers"]
    assert report["examples_detail"][2]["retrieval_covered"] is None
