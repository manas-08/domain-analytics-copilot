"""SQL policy checks and read-only execution."""

import pytest

from analytics_copilot.schema_retrieval.catalog import load_schema
from analytics_copilot.sql.execute import (
    QueryExecutionError,
    _quote_mixed_case_tables,
    create_readonly_engine,
    execute_select,
)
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


def _schema(database_url):
    engine = create_readonly_engine(database_url)
    try:
        return load_schema(engine)
    finally:
        engine.dispose()


def test_example_query_is_accepted_and_returns_production_failures(database_url):
    validation = validate_sql(FAILED_SQL, _schema(database_url))
    assert validation.accepted
    assert set(validation.parameter_names) == {"start_date", "end_date"}
    result = execute_select(
        database_url,
        FAILED_SQL,
        {
            "start_date": "2026-10-01 00:00:00",
            "end_date": "2026-11-01 00:00:00",
        },
    )
    assert result.rows == (("server-A", 4), ("server-C", 1))


def test_rejects_writes_unknown_names_and_multiple_statements(database_url):
    schema = _schema(database_url)
    rejected = [
        "DELETE FROM Servers",
        "DROP TABLE Servers",
        "INSERT INTO Servers (server_id, hostname, environment) VALUES (9, 'x', 'y')",
        "SELECT hostname FROM Servers; DROP TABLE Servers",
        "SELECT missing_column FROM Servers",
        "SELECT * FROM UnknownTable",
        "SELECT load_extension('x')",
        "",
    ]
    for sql in rejected:
        result = validate_sql(sql, schema)
        assert not result.accepted, sql


def test_read_only_connection_rejects_delete_even_without_validation(database_url):
    with pytest.raises(QueryExecutionError):
        execute_select(database_url, "DELETE FROM Servers")
    remaining = execute_select(database_url, "SELECT COUNT(*) FROM Servers")
    assert remaining.rows == ((4,),)


def test_postgres_quoting_preserves_named_parameters():
    quoted = _quote_mixed_case_tables(
        FAILED_SQL,
        {"servers": "Servers", "health_checks": "Health_Checks"},
    )
    assert '"Servers"' in quoted
    assert '"Health_Checks"' in quoted
    assert ":start_date" in quoted
    assert ":end_date" in quoted
    assert "%(" not in quoted
    unchanged = _quote_mixed_case_tables(
        "SELECT hostname FROM servers",
        {"servers": "servers"},
    )
    assert unchanged == "SELECT hostname FROM servers"


def test_query_timeout(database_url):
    sql = """
    WITH RECURSIVE c(x) AS (
        SELECT 1
        UNION ALL
        SELECT x + 1 FROM c WHERE x < 50000000
    )
    SELECT MAX(x) FROM c
    """
    with pytest.raises(QueryExecutionError, match="timeout"):
        execute_select(database_url, sql, timeout_seconds=0.2)
