"""Prediction rows stay independent of the scorer."""

from evaluation.run_model import predict_questions
from tests.conftest import FIXED_NOW

QUESTION = (
    "Which production servers experienced the highest number of "
    "failed health checks this month?"
)


class FixedSql:
    def __init__(self) -> None:
        self.schema_ddl = ""
        self.parameters = None

    def generate(self, question: str, schema_ddl: str, parameters=None) -> str:
        self.schema_ddl = schema_ddl
        self.parameters = parameters
        return "SELECT hostname FROM Servers"


def test_predictions_include_retrieved_schema_and_month(database_url):
    generator = FixedSql()
    predictions = predict_questions(
        [{"question": QUESTION, "sql": "SELECT 1", "split": "test"}],
        database_url,
        generator,
        now=FIXED_NOW,
    )
    assert predictions[0]["parameters"]["start_date"] == "2026-10-01 00:00:00"
    assert predictions[0]["gold_sql"] == "SELECT 1"
    assert predictions[0]["retrieved_tables"] == ["Health_Checks", "Servers"]
    assert "CREATE TABLE Health_Checks" in generator.schema_ddl
    assert "Resource_Metrics" not in generator.schema_ddl
