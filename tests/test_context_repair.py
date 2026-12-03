"""Schema sample values and one-shot repair."""

from analytics_copilot.pipeline import ExecutionLimits, answer_question
from analytics_copilot.schema_retrieval.catalog import load_schema, render_schema_prompt
from analytics_copilot.sql.execute import create_readonly_engine
from tests.conftest import FIXED_NOW

QUESTION = (
    "Which production servers experienced the highest number of "
    "failed health checks this month?"
)
GOOD_SQL = """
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


class RepairingSql:
    def __init__(self) -> None:
        self.generate_calls = 0
        self.repair_calls = 0
        self.seen_schema = ""
        self.repair_errors: tuple[str, ...] = ()

    def generate(self, question: str, schema_ddl: str, parameters=None) -> str:
        self.generate_calls += 1
        self.seen_schema = schema_ddl
        return "SELECT nope FROM Servers"

    def repair(
        self,
        question: str,
        schema_ddl: str,
        *,
        failed_sql: str,
        errors,
        parameters=None,
    ) -> str:
        self.repair_calls += 1
        self.repair_errors = tuple(errors)
        return GOOD_SQL


def test_schema_prompt_includes_status_example_values(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    prompt = render_schema_prompt(schema, engine, sample_limit=8)
    engine.dispose()
    assert "CREATE TABLE Health_Checks" in prompt
    assert "Health_Checks.status example values:" in prompt
    assert "'Failed'" in prompt
    assert "'Healthy'" in prompt
    assert "Incidents.status example values:" in prompt
    assert "'Open'" in prompt


def test_pipeline_repairs_once_after_schema_error(database_url):
    generator = RepairingSql()
    response = answer_question(
        database_url,
        QUESTION,
        generator,
        dialect="sqlite",
        now=FIXED_NOW,
        limits=ExecutionLimits(repair_attempts=1),
    )
    assert generator.generate_calls == 1
    assert generator.repair_calls == 1
    assert generator.repair_errors
    assert "example values:" in generator.seen_schema
    assert response.status == "ok"
    assert response.repaired is True
    assert response.rows == (("server-A", 4), ("server-C", 1))


def test_pipeline_skips_repair_when_disabled(database_url):
    generator = RepairingSql()
    response = answer_question(
        database_url,
        QUESTION,
        generator,
        dialect="sqlite",
        now=FIXED_NOW,
        limits=ExecutionLimits(repair_attempts=0),
    )
    assert generator.repair_calls == 0
    assert response.status == "rejected"
    assert response.repaired is False
