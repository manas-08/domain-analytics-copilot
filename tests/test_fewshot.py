"""Few-shot verified example retrieval and prompt wiring."""

from pathlib import Path

from analytics_copilot.generation.fewshot import FewShotExample, FewShotStore, format_few_shot_block
from analytics_copilot.generation.prompt import build_user_message
from analytics_copilot.pipeline import ExecutionLimits, answer_question
from tests.conftest import FIXED_NOW

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "data" / "infrastructure_examples.jsonl"


class CapturingSql:
    def __init__(self, sql: str) -> None:
        self.sql = sql
        self.seen_examples = None

    def generate(self, question: str, schema_ddl: str, parameters=None, examples=None) -> str:
        self.seen_examples = list(examples or [])
        return self.sql


def test_store_excludes_test_and_locked_splits():
    store = FewShotStore.from_jsonl(
        EXAMPLES,
        allowed_splits={"train", "validation"},
    )
    assert store.examples
    assert all(
        "at least one open incident" not in example.question.lower()
        for example in store.examples
    )


def test_retrieve_prefers_similar_train_questions():
    store = FewShotStore.from_jsonl(
        EXAMPLES,
        allowed_splits={"train", "validation"},
    )
    hits = store.retrieve(
        "Which hostnames currently have zero Open incidents?",
        limit=3,
        schema_id="infrastructure_monitoring",
    )
    assert len(hits) == 3
    assert any("open" in example.question.lower() for example in hits)
    assert all(
        example.question.lower()
        != "which hostnames currently have zero open incidents?"
        for example in hits
    )


def test_prompt_includes_examples_only_when_present():
    bare = build_user_message("Q?", "CREATE TABLE T (id INTEGER);")
    assert "Examples:" not in bare
    assert "Follow the style of the examples." not in bare
    with_examples = build_user_message(
        "Q?",
        "CREATE TABLE T (id INTEGER);",
        examples=[FewShotExample("How many rows?", "SELECT COUNT(*) FROM T")],
    )
    assert "Examples:" in with_examples
    assert "Follow the style of the examples." in with_examples
    assert "SELECT COUNT(*) FROM T" in with_examples
    assert format_few_shot_block([]) == ""


def test_pipeline_passes_few_shot_examples(database_url):
    store = FewShotStore.from_jsonl(
        EXAMPLES,
        allowed_splits={"train", "validation"},
    )
    generator = CapturingSql(
        "SELECT hostname FROM Servers WHERE environment = 'Production' ORDER BY hostname"
    )
    response = answer_question(
        database_url,
        "Name every hostname that lives in Production.",
        generator,
        dialect="sqlite",
        now=FIXED_NOW,
        limits=ExecutionLimits(few_shot_limit=2, repair_attempts=0),
        few_shot_store=store,
        schema_id="infrastructure_monitoring",
    )
    assert response.status == "ok"
    assert response.few_shot_count == 2
    assert generator.seen_examples is not None
    assert len(generator.seen_examples) == 2
