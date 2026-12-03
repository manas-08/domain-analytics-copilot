"""HTTP API tests. The model is not loaded."""

from fastapi.testclient import TestClient

from analytics_copilot.api.app import create_app
from analytics_copilot.config import Settings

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
MONTH = {
    "start_date": "2026-10-01 00:00:00",
    "end_date": "2026-11-01 00:00:00",
}


class FixedSql:
    def generate(self, question: str, schema_ddl: str, parameters=None) -> str:
        return FAILED_SQL


def _client(database_url, generator=None):
    settings = Settings(database_url=database_url, load_model=False)
    application = create_app(settings, generator)
    return TestClient(application)


def test_health_and_schema_retrieval(database_url):
    with _client(database_url) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["model_enabled"] is False
        assert health.json()["model_name"] is None
        assert health.json()["adapter_path"] is None
        assert health.json()["post_generation_rules"] is False

        full = client.get("/schema")
        assert full.status_code == 200
        assert len(full.json()["tables"]) == 4

        relevant = client.get("/schema", params={"question": QUESTION})
        names = [table["name"] for table in relevant.json()["tables"]]
        assert names == ["Health_Checks", "Servers"]


def test_execute_endpoint_runs_the_sample_question(database_url):
    with _client(database_url) as client:
        response = client.post(
            "/execute",
            json={"sql": FAILED_SQL, "parameters": MONTH},
        )
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["rows"] == [["server-A", 4], ["server-C", 1]]
    assert "hostname=server-A" in body["explanation"]
    assert body["chart"]["data"][0]["type"] == "bar"


def test_execute_rejects_a_write(database_url):
    with _client(database_url) as client:
        response = client.post("/execute", json={"sql": "DROP TABLE Servers"})
        remaining = client.post(
            "/execute",
            json={"sql": "SELECT COUNT(*) FROM Servers"},
        )
    assert response.json()["status"] == "rejected"
    assert remaining.json()["rows"] == [[4]]


def test_query_requires_a_generator(database_url):
    with _client(database_url) as client:
        response = client.post("/query", json={"question": QUESTION})
    assert response.status_code == 503


def test_query_uses_the_injected_generator(database_url):
    with _client(database_url, FixedSql()) as client:
        response = client.post(
            "/query",
            json={"question": QUESTION, "parameters": MONTH},
        )
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["rows"][0] == ["server-A", 4]
    assert body["retrieved_tables"] == ["Health_Checks", "Servers"]
    assert "Resource_Metrics" not in body["schema_ddl"]
