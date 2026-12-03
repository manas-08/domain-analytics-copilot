"""Prompt text shared by inference and LoRA training.

The user message is the training contract. Chat wrapping happens only when
a tokenizer is available, so dataset files can store the question and schema
without baking in one model's special tokens.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from analytics_copilot.generation.fewshot import FewShotExample, format_few_shot_block

_SQL_FENCE = re.compile(r"```sql\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_ANY_FENCE = re.compile(r"```\s*(.*?)```", re.DOTALL)


class SqlGenerator(Protocol):
    """Turns a question and a schema listing into one SQL statement."""

    def generate(
        self,
        question: str,
        schema_ddl: str,
        parameters: Mapping[str, object] | None = None,
        examples: Sequence[FewShotExample] | None = None,
    ) -> str:
        """Return one SQL statement."""


class GenerationError(Exception):
    """The generator could not produce a SQL statement."""


def build_user_message(
    question: str,
    schema_ddl: str,
    parameters: Mapping[str, object] | None = None,
    examples: Sequence[FewShotExample] | None = None,
) -> str:
    """Build the user turn for text-to-SQL.

    Args:
        question: Natural-language question.
        schema_ddl: CREATE TABLE statements for the retrieved tables.
        parameters: Named bind values, such as the start and end of "this month".
            The model is told to keep the names in the SQL. The values are shown
            so it does not invent a calendar year.
        examples: Optional verified question/SQL pairs shown before the question.

    Returns:
        The message body, without model-specific chat tokens.
    """
    example_list = list(examples or ())
    example_block = format_few_shot_block(example_list)
    style_line = (
        "Follow the style of the examples.\n"
        if example_list
        else ""
    )
    return (
        "Write one read-only SQL query for the question.\n"
        "Use only tables and columns in the schema.\n"
        "When the question needs a date range, filter with :start_date and :end_date.\n"
        f"{style_line}"
        "\n"
        f"Schema:\n{schema_ddl.strip()}\n"
        "\n"
        f"{example_block}"
        f"{_parameter_block(parameters)}"
        f"Question:\n{question.strip()}\n"
    )


def build_repair_user_message(
    question: str,
    schema_ddl: str,
    *,
    failed_sql: str,
    errors: tuple[str, ...] | list[str],
    parameters: Mapping[str, object] | None = None,
    examples: Sequence[FewShotExample] | None = None,
) -> str:
    """Build a one-shot repair turn after validation or execution failed.

    Keeps the same schema and question contract as ``build_user_message``, and
    adds the failed statement plus error text so the model can correct once.
    """
    error_lines = "\n".join(f"- {item}" for item in errors) or "- Unknown error"
    example_list = list(examples or ())
    example_block = format_few_shot_block(example_list)
    style_line = (
        "Follow the style of the examples.\n"
        if example_list
        else ""
    )
    return (
        "The previous SQL failed validation or execution.\n"
        "Write one corrected read-only SQL query for the question.\n"
        "Use only tables and columns in the schema.\n"
        "Match example values in the schema comments exactly, including case.\n"
        "When the question needs a date range, filter with :start_date and :end_date.\n"
        f"{style_line}"
        "\n"
        f"Failed SQL:\n{failed_sql.strip()}\n"
        "\n"
        f"Errors:\n{error_lines}\n"
        "\n"
        f"Schema:\n{schema_ddl.strip()}\n"
        "\n"
        f"{example_block}"
        f"{_parameter_block(parameters)}"
        f"Question:\n{question.strip()}\n"
    )


def render_model_prompt(
    tokenizer: Any,
    question: str,
    schema_ddl: str,
    parameters: Mapping[str, object] | None = None,
    examples: Sequence[FewShotExample] | None = None,
) -> str:
    """Wrap the user message with the tokenizer chat template when one exists.

    Args:
        tokenizer: Hugging Face tokenizer, or a test double with the same method.
        question: Natural-language question.
        schema_ddl: Retrieved schema text.
        parameters: Named bind values forwarded into the user message.
        examples: Optional verified question/SQL pairs.

    Returns:
        The string to feed the model, ending where the SQL completion starts.
    """
    message = build_user_message(question, schema_ddl, parameters, examples)
    return _wrap_chat(tokenizer, message)


def render_repair_model_prompt(
    tokenizer: Any,
    question: str,
    schema_ddl: str,
    *,
    failed_sql: str,
    errors: tuple[str, ...] | list[str],
    parameters: Mapping[str, object] | None = None,
    examples: Sequence[FewShotExample] | None = None,
) -> str:
    """Wrap a repair user message with the tokenizer chat template when present."""
    message = build_repair_user_message(
        question,
        schema_ddl,
        failed_sql=failed_sql,
        errors=errors,
        parameters=parameters,
        examples=examples,
    )
    return _wrap_chat(tokenizer, message)


def _wrap_chat(tokenizer: Any, message: str) -> str:
    chat_template = getattr(tokenizer, "chat_template", None)
    apply = getattr(tokenizer, "apply_chat_template", None)
    if chat_template and apply is not None:
        return apply(
            [{"role": "user", "content": message}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return message + "SQL:\n"


def _parameter_block(parameters: Mapping[str, object] | None) -> str:
    if not parameters:
        return ""
    lines = [f":{name} = {value}" for name, value in parameters.items()]
    return (
        "Parameters:\n"
        + "\n".join(lines)
        + "\n"
        + "Use these parameter names in the SQL. Do not paste the literal values.\n"
        "\n"
    )


def extract_sql(text: str) -> str:
    """Pull a SQL statement out of a model completion.

    Args:
        text: Raw decoded generation, which may include a fence or prose.

    Returns:
        The first statement, without a trailing semicolon.
    """
    fenced = _SQL_FENCE.search(text) or _ANY_FENCE.search(text)
    body = fenced.group(1) if fenced else text
    if "SQL:" in body:
        body = body.split("SQL:", 1)[1]
    body = body.strip()
    if ";" in body:
        body = body.split(";", 1)[0]
    return body.strip()
