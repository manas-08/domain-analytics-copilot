"""Connect retrieval, generation, validation, and execution.

The generator sees only the retrieved schema, enriched with example values
when a live engine is available. Validation then checks the statement against
the full catalog. One repair attempt is allowed after validation or execution
failure when the generator implements ``repair``.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from analytics_copilot.generation.fewshot import FewShotStore
from analytics_copilot.generation.intent import intent_errors, result_intent_errors
from analytics_copilot.generation.prompt import GenerationError, SqlGenerator
from analytics_copilot.generation.rules import apply_generation_rules
from analytics_copilot.interpret.explain import build_chart, explain_rejection, explain_rows
from analytics_copilot.query.time_range import resolve_time_parameters
from analytics_copilot.schema_retrieval.catalog import (
    DatabaseSchema,
    load_schema,
    render_ddl,
    render_schema_prompt,
)
from analytics_copilot.schema_retrieval.retrieve import retrieve_relevant_schema
from analytics_copilot.sql.execute import (
    QueryExecutionError,
    create_readonly_engine,
    execute_on_engine,
)
from analytics_copilot.sql.validate import validate_sql


@dataclass(frozen=True)
class ExecutionLimits:
    """Runtime caps for one query."""

    timeout_seconds: float = 5.0
    max_rows: int = 200
    schema_table_limit: int = 4
    repair_attempts: int = 1
    sample_value_limit: int = 8
    few_shot_limit: int = 3


@dataclass(frozen=True)
class CopilotResponse:
    """Structured result of a question or a direct SQL request."""

    question: str
    schema_ddl: str
    sql: str | None
    status: str
    errors: tuple[str, ...]
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    truncated: bool
    explanation: str
    chart: dict[str, Any] | None
    retrieved_tables: tuple[str, ...] = ()
    repaired: bool = False
    few_shot_count: int = 0


def answer_question(
    database_url: str,
    question: str,
    generator: SqlGenerator,
    *,
    dialect: str,
    limits: ExecutionLimits | None = None,
    now: datetime | None = None,
    parameters: Mapping[str, Any] | None = None,
    few_shot_store: FewShotStore | None = None,
    schema_id: str | None = None,
) -> CopilotResponse:
    """Answer one natural-language question.

    Args:
        database_url: Database to read.
        question: User question.
        generator: Component that writes SQL. Tests can pass a fixed statement.
        dialect: sqlglot dialect name.
        limits: Timeout, row cap, schema-retrieval cap, and repair budget.
        now: Clock for phrases such as "this month".
        parameters: Explicit bind values. These override values inferred from
            the question.
        few_shot_store: Optional verified Q→SQL pool for prompt examples.
        schema_id: Prefer few-shot examples from this schema when present.

    Returns:
        The generated SQL, validation outcome, rows, and a grounded explanation.
    """
    limits = limits or ExecutionLimits()
    clock = now or datetime.now()
    supplied = dict(parameters or {})
    resolved = resolve_time_parameters(question, clock)
    resolved.update(supplied)
    examples = []
    if few_shot_store is not None and limits.few_shot_limit > 0:
        examples = few_shot_store.retrieve(
            question,
            limit=limits.few_shot_limit,
            schema_id=schema_id,
        )
    engine = create_readonly_engine(database_url)
    try:
        schema = load_schema(engine)
        relevant = retrieve_relevant_schema(
            schema,
            question,
            limit=limits.schema_table_limit,
        )
        retrieved_tables = tuple(table.name for table in relevant.tables)
        schema_ddl = render_schema_prompt(
            relevant,
            engine,
            sample_limit=limits.sample_value_limit,
        )
        try:
            try:
                sql = generator.generate(
                    question,
                    schema_ddl,
                    parameters=resolved,
                    examples=examples,
                )
            except TypeError:
                # Test doubles may not accept the examples keyword yet.
                sql = generator.generate(question, schema_ddl, parameters=resolved)
        except GenerationError as exc:
            return _failed(
                question=question,
                schema_ddl=schema_ddl,
                sql=None,
                status="generation_error",
                errors=(str(exc),),
                retrieved_tables=retrieved_tables,
                few_shot_count=len(examples),
            )
        if not isinstance(sql, str) or not sql.strip():
            return _failed(
                question=question,
                schema_ddl=schema_ddl,
                sql=None,
                status="generation_error",
                errors=("The generator did not return a SQL statement.",),
                retrieved_tables=retrieved_tables,
                few_shot_count=len(examples),
            )
        sql = apply_generation_rules(sql, question, resolved, dialect=dialect)
        response = _finish(
            engine,
            schema,
            sql,
            question=question,
            schema_ddl=schema_ddl,
            dialect=dialect,
            limits=limits,
            parameters=resolved,
            retrieved_tables=retrieved_tables,
            few_shot_count=len(examples),
        )
        if response.status not in {"rejected", "execution_error"}:
            return response
        repair = getattr(generator, "repair", None)
        if repair is None or limits.repair_attempts <= 0:
            return response
        try:
            try:
                repaired_sql = repair(
                    question,
                    schema_ddl,
                    failed_sql=response.sql or sql,
                    errors=response.errors,
                    parameters=resolved,
                    examples=examples,
                )
            except TypeError:
                repaired_sql = repair(
                    question,
                    schema_ddl,
                    failed_sql=response.sql or sql,
                    errors=response.errors,
                    parameters=resolved,
                )
        except GenerationError:
            return response
        if not isinstance(repaired_sql, str) or not repaired_sql.strip():
            return response
        repaired_sql = apply_generation_rules(
            repaired_sql,
            question,
            resolved,
            dialect=dialect,
        )
        repaired = _finish(
            engine,
            schema,
            repaired_sql,
            question=question,
            schema_ddl=schema_ddl,
            dialect=dialect,
            limits=limits,
            parameters=resolved,
            retrieved_tables=retrieved_tables,
            few_shot_count=len(examples),
        )
        if repaired.status == "ok":
            return CopilotResponse(
                question=repaired.question,
                schema_ddl=repaired.schema_ddl,
                sql=repaired.sql,
                status=repaired.status,
                errors=repaired.errors,
                columns=repaired.columns,
                rows=repaired.rows,
                truncated=repaired.truncated,
                explanation=repaired.explanation,
                chart=repaired.chart,
                retrieved_tables=repaired.retrieved_tables,
                repaired=True,
                few_shot_count=len(examples),
            )
        return repaired
    finally:
        engine.dispose()


def run_sql(
    database_url: str,
    sql: str,
    *,
    dialect: str,
    limits: ExecutionLimits | None = None,
    parameters: Mapping[str, Any] | None = None,
) -> CopilotResponse:
    """Validate and execute SQL without calling a generator.

    Args:
        database_url: Database to read.
        sql: Statement to check and run.
        dialect: sqlglot dialect name.
        limits: Timeout and row cap.
        parameters: Bind values for named parameters.

    Returns:
        The same response shape as ``answer_question``. Schema text is the
        full catalog, because retrieval is not used on this path.
    """
    limits = limits or ExecutionLimits()
    engine = create_readonly_engine(database_url)
    try:
        schema = load_schema(engine)
        return _finish(
            engine,
            schema,
            sql,
            question="",
            schema_ddl=render_ddl(schema),
            dialect=dialect,
            limits=limits,
            parameters=dict(parameters or {}),
            retrieved_tables=(),
        )
    finally:
        engine.dispose()


def _finish(
    engine,
    schema: DatabaseSchema,
    sql: str,
    *,
    question: str,
    schema_ddl: str,
    dialect: str,
    limits: ExecutionLimits,
    parameters: Mapping[str, Any],
    retrieved_tables: tuple[str, ...],
    few_shot_count: int = 0,
) -> CopilotResponse:
    validation = validate_sql(sql, schema, dialect=dialect)
    errors = list(validation.errors)
    if validation.accepted:
        missing = [
            name for name in validation.parameter_names if name not in parameters
        ]
        errors.extend(f"Missing value for parameter '{name}'." for name in missing)
        errors.extend(intent_errors(sql, question, dialect=dialect))
    shown_sql = validation.sql or sql
    if errors:
        return _failed(
            question=question,
            schema_ddl=schema_ddl,
            sql=shown_sql,
            status="rejected",
            errors=tuple(errors),
            retrieved_tables=retrieved_tables,
            few_shot_count=few_shot_count,
        )
    bound = {name: parameters[name] for name in validation.parameter_names}
    try:
        result = execute_on_engine(
            engine,
            shown_sql,
            bound,
            timeout_seconds=limits.timeout_seconds,
            max_rows=limits.max_rows,
        )
    except QueryExecutionError as exc:
        return _failed(
            question=question,
            schema_ddl=schema_ddl,
            sql=shown_sql,
            status="execution_error",
            errors=(str(exc),),
            retrieved_tables=retrieved_tables,
            few_shot_count=few_shot_count,
        )
    shape_errors = result_intent_errors(question, result.columns, result.rows)
    if shape_errors:
        return _failed(
            question=question,
            schema_ddl=schema_ddl,
            sql=shown_sql,
            status="rejected",
            errors=shape_errors,
            retrieved_tables=retrieved_tables,
            few_shot_count=few_shot_count,
        )
    return CopilotResponse(
        question=question,
        schema_ddl=schema_ddl,
        sql=shown_sql,
        status="ok",
        errors=(),
        columns=result.columns,
        rows=result.rows,
        truncated=result.truncated,
        explanation=explain_rows(
            result.columns,
            result.rows,
            truncated=result.truncated,
        ),
        chart=build_chart(result.columns, result.rows),
        retrieved_tables=retrieved_tables,
        few_shot_count=few_shot_count,
    )


def _failed(
    *,
    question: str,
    schema_ddl: str,
    sql: str | None,
    status: str,
    errors: tuple[str, ...],
    retrieved_tables: tuple[str, ...] = (),
    few_shot_count: int = 0,
) -> CopilotResponse:
    return CopilotResponse(
        question=question,
        schema_ddl=schema_ddl,
        sql=sql,
        status=status,
        errors=errors,
        columns=(),
        rows=(),
        truncated=False,
        explanation=explain_rejection(errors),
        chart=None,
        retrieved_tables=retrieved_tables,
        few_shot_count=few_shot_count,
    )
