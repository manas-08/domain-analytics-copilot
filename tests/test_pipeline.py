"""The question pipeline keeps retrieval, generation, and execution apart."""

from analytics_copilot.generation.prompt import GenerationError
from analytics_copilot.pipeline import answer_question, run_sql
from analytics_copilot.query.time_range import resolve_time_parameters
from tests.conftest import FIXED_NOW

QUESTION = (
    "Which production servers experienced the highest number of "
    "failed health checks this month?"
)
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


class FixedSql:
    def __init__(self, sql: str) -> None:
        self.sql = sql
        self.seen_schema = ""
        self.seen_parameters = None

    def generate(self, question: str, schema_ddl: str, parameters=None) -> str:
        self.seen_schema = schema_ddl
        self.seen_parameters = parameters
        return self.sql


class BrokenGenerator:
    def generate(self, question: str, schema_ddl: str, parameters=None) -> str:
        raise GenerationError("model unavailable")


def test_this_month_covers_the_clock_month():
    parameters = resolve_time_parameters(QUESTION, FIXED_NOW)
    assert parameters == {
        "start_date": "2026-10-01 00:00:00",
        "end_date": "2026-11-01 00:00:00",
    }
    assert resolve_time_parameters("list servers", FIXED_NOW) == {}


def test_pipeline_shows_retrieved_schema_and_grounds_the_answer(database_url):
    generator = FixedSql(FAILED_SQL)
    response = answer_question(
        database_url,
        QUESTION,
        generator,
        dialect="sqlite",
        now=FIXED_NOW,
    )
    assert "CREATE TABLE Health_Checks" in generator.seen_schema
    assert "CREATE TABLE Servers" in generator.seen_schema
    assert "Resource_Metrics" not in generator.seen_schema
    assert generator.seen_parameters["start_date"] == "2026-10-01 00:00:00"
    assert generator.seen_parameters["end_date"] == "2026-11-01 00:00:00"
    assert response.status == "ok"
    assert response.retrieved_tables == ("Health_Checks", "Servers")
    assert response.rows == (("server-A", 4), ("server-C", 1))
    assert "hostname=server-A" in response.explanation
    assert "failed_checks=4" in response.explanation
    assert "server-B" not in response.explanation
    assert response.chart is not None
    assert "server-A" in response.chart["data"][0]["x"]


def test_validation_uses_the_full_schema_when_retrieval_omits_a_table(database_url):
    generator = FixedSql("SELECT hostname, severity FROM Incidents i JOIN Servers s ON s.server_id = i.server_id")
    response = answer_question(
        database_url,
        QUESTION,
        generator,
        dialect="sqlite",
        now=FIXED_NOW,
    )
    assert "Incidents" not in generator.seen_schema
    assert response.status == "ok"
    assert response.rows


def test_rejected_write_does_not_change_the_database(database_url):
    response = answer_question(
        database_url,
        QUESTION,
        FixedSql("DROP TABLE Servers"),
        dialect="sqlite",
        now=FIXED_NOW,
    )
    assert response.status == "rejected"
    assert response.chart is None
    assert response.explanation.startswith("The query was not executed.")
    follow_up = run_sql(
        database_url,
        "SELECT COUNT(*) AS server_count FROM Servers",
        dialect="sqlite",
    )
    assert follow_up.rows == ((4,),)


def test_unbound_date_filters_are_stripped(database_url):
    response = answer_question(
        database_url,
        "Which servers failed health checks?",
        FixedSql(FAILED_SQL),
        dialect="sqlite",
        now=FIXED_NOW,
    )
    assert response.status == "ok"
    assert response.sql is not None
    assert ":start_date" not in response.sql
    assert ":end_date" not in response.sql
    assert response.rows


def test_generation_error_does_not_execute_sql(database_url):
    response = answer_question(
        database_url,
        QUESTION,
        BrokenGenerator(),
        dialect="sqlite",
        now=FIXED_NOW,
    )
    assert response.status == "generation_error"
    assert response.rows == ()


def test_zero_open_having_pattern_is_rewritten(database_url):
    bad_sql = (
        "SELECT DISTINCT s.hostname FROM Servers s "
        "LEFT JOIN Incidents i ON s.server_id = i.server_id "
        "WHERE i.status = 'Open' GROUP BY s.hostname "
        "HAVING COUNT(*) = 0 ORDER BY s.hostname"
    )
    response = answer_question(
        database_url,
        "Which hostnames currently have zero Open incidents?",
        FixedSql(bad_sql),
        dialect="sqlite",
        now=FIXED_NOW,
    )
    assert response.status == "ok"
    assert response.sql is not None
    assert "HAVING" not in response.sql.upper()
    assert "incident_id IS NULL" in response.sql


def test_single_highest_cpu_raw_order_is_rewritten(database_url):
    bad_sql = (
        "SELECT DISTINCT s.hostname FROM Servers s "
        "JOIN Resource_Metrics r ON s.server_id = r.server_id "
        "ORDER BY r.cpu_percent DESC LIMIT 1"
    )
    response = answer_question(
        database_url,
        "Return the single hostname with the highest recorded CPU percent.",
        FixedSql(bad_sql),
        dialect="sqlite",
        now=FIXED_NOW,
    )
    assert response.status == "ok"
    assert response.sql is not None
    assert "MAX(r.cpu_percent)" in response.sql
    assert len(response.rows) == 1
