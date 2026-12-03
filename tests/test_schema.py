"""Schema reflection and question-time table selection."""

import json
from pathlib import Path

from sqlalchemy import create_engine

from analytics_copilot.schema_retrieval.catalog import load_schema, render_ddl
from analytics_copilot.schema_retrieval.retrieve import retrieve_relevant_schema
from analytics_copilot.sql.execute import create_readonly_engine
from analytics_copilot.sql.validate import validate_sql

EXAMPLES = Path("data/infrastructure_examples.jsonl")
FAILED_CHECKS = (
    "Which production servers experienced the highest number of "
    "failed health checks this month?"
)


def test_sample_schema_exposes_keys_and_relationships(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    engine.dispose()

    names = {table.name for table in schema.tables}
    assert names == {"Servers", "Health_Checks", "Incidents", "Resource_Metrics"}
    servers = schema.table("servers")
    assert servers is not None
    assert servers.column("server_id").primary_key
    health = schema.table("Health_Checks")
    assert health.foreign_keys[0].referred_table.lower() == "servers"
    ddl = render_ddl(schema)
    assert "FOREIGN KEY (server_id) REFERENCES Servers (server_id)" in ddl


def test_failed_check_question_retrieves_only_the_joined_tables(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    engine.dispose()
    relevant = retrieve_relevant_schema(schema, FAILED_CHECKS, limit=4)
    assert [table.name for table in relevant.tables] == ["Health_Checks", "Servers"]


def test_singular_server_keeps_the_servers_table(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    engine.dispose()
    relevant = retrieve_relevant_schema(
        schema,
        "How many failed health checks did each production server have this month?",
        limit=2,
    )
    assert [table.name for table in relevant.tables] == ["Health_Checks", "Servers"]


def test_incident_question_pulls_servers_via_foreign_key(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    engine.dispose()
    relevant = retrieve_relevant_schema(
        schema,
        "Which open incidents have high severity?",
        limit=4,
    )
    assert [table.name for table in relevant.tables] == ["Incidents", "Servers"]
    assert "Resource_Metrics" not in [table.name for table in relevant.tables]


def test_utilization_synonym_retrieves_resource_metrics(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    engine.dispose()
    relevant = retrieve_relevant_schema(
        schema,
        "Show memory utilization by hostname",
        limit=4,
    )
    assert [table.name for table in relevant.tables] == ["Resource_Metrics", "Servers"]


def test_hostname_plural_and_fk_cover_servers(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    engine.dispose()
    relevant = retrieve_relevant_schema(
        schema,
        "Which hostnames currently have zero Open incidents?",
        limit=4,
    )
    names = [table.name for table in relevant.tables]
    assert names[0] == "Incidents"
    assert "Servers" in names


def test_domain_examples_match_the_live_schema(database_url):
    engine = create_readonly_engine(database_url)
    schema = load_schema(engine)
    engine.dispose()
    for line in EXAMPLES.read_text(encoding="utf-8").splitlines():
        example = json.loads(line)
        result = validate_sql(example["sql"], schema)
        assert result.accepted, (example["question"], result.errors)
