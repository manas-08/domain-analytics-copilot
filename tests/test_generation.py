"""Prompt construction. No model weights are loaded."""

from analytics_copilot.generation.prompt import (
    build_user_message,
    extract_sql,
    render_model_prompt,
)
from training.train_lora import build_parser


class FakeTokenizer:
    chat_template = "chat"
    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        assert add_generation_prompt is True
        return messages[0]["content"] + "ASSISTANT:\n"


def test_user_message_contains_schema_question_and_date_parameters():
    message = build_user_message("How many servers?", "CREATE TABLE Servers (server_id INTEGER);")
    assert "CREATE TABLE Servers" in message
    assert "How many servers?" in message
    assert ":start_date" in message
    assert ":end_date" in message


def test_user_message_shows_resolved_parameter_values():
    message = build_user_message(
        "Which servers failed this month?",
        "CREATE TABLE Health_Checks (check_timestamp TEXT);",
        {
            "start_date": "2026-10-01 00:00:00",
            "end_date": "2026-11-01 00:00:00",
        },
    )
    assert ":start_date = 2026-10-01 00:00:00" in message
    assert ":end_date = 2026-11-01 00:00:00" in message
    assert "Do not paste the literal values." in message


def test_extract_sql_from_fences_and_prose():
    assert extract_sql("```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("Here is the query:\nSQL: SELECT hostname FROM Servers;") == (
        "SELECT hostname FROM Servers"
    )


def test_chat_template_is_applied_when_the_tokenizer_has_one():
    prompt = render_model_prompt(FakeTokenizer(), "How many servers?", "CREATE TABLE Servers (id INTEGER);")
    assert prompt.endswith("ASSISTANT:\n")
    assert "How many servers?" in prompt


def test_training_parser_defaults_to_the_compact_qwen_model():
    parser = build_parser()
    assert parser.get_default("model") == "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    assert parser.get_default("lora_rank") == 8
