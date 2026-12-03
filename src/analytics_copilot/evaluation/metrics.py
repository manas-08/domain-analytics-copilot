"""Scores for text-to-SQL experiments.

These functions compare statements and result rows. They do not load a model.
Inference latency is recorded only when a caller supplies it.
Retrieval coverage is scored only when a caller supplies the retrieved tables.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from analytics_copilot.schema_retrieval.catalog import DatabaseSchema
from analytics_copilot.sql.validate import normalized_sql, schema_error_messages


@dataclass(frozen=True)
class ExampleScore:
    """Scores for one predicted statement."""

    syntax_valid: bool
    schema_correct: bool
    exact_match: bool
    execution_match: bool | None
    execution_success: bool
    retrieval_covered: bool | None = None
    errors: tuple[str, ...] = ()


def syntax_valid(sql: str, *, dialect: str = "sqlite") -> bool:
    """Return whether ``sql`` parses as exactly one statement."""
    try:
        statements = [item for item in sqlglot.parse(sql, read=dialect) if item is not None]
    except SqlglotError:
        return False
    return len(statements) == 1


def exact_match(predicted: str, gold: str, *, dialect: str = "sqlite") -> bool:
    """Return whether two statements match after sqlglot normalization."""
    left = normalized_sql(predicted, dialect=dialect)
    right = normalized_sql(gold, dialect=dialect)
    if left is None or right is None:
        return False
    return left == right


def schema_is_correct(
    sql: str,
    schema: DatabaseSchema,
    *,
    dialect: str = "sqlite",
) -> bool:
    """Return whether referenced tables and columns exist."""
    return schema_error_messages(sql, schema, dialect=dialect) == ()


def referenced_tables(
    sql: str,
    schema: DatabaseSchema,
    *,
    dialect: str = "sqlite",
) -> list[str]:
    """Return catalog table names used by ``sql``, in statement order."""
    try:
        expression = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return []
    cte_names = {
        node.alias.lower()
        for node in expression.find_all(exp.CTE)
        if node.alias
    }
    names: list[str] = []
    seen: set[str] = set()
    for table in expression.find_all(exp.Table):
        if not table.name or table.name.lower() in cte_names:
            continue
        reflected = schema.table(table.name)
        actual = reflected.name if reflected is not None else table.name
        key = actual.lower()
        if key in seen:
            continue
        seen.add(key)
        names.append(actual)
    return names


def retrieval_covers(
    retrieved_tables: Sequence[str],
    gold_sql: str,
    schema: DatabaseSchema,
    *,
    dialect: str = "sqlite",
) -> bool:
    """Return whether every gold table appears among the retrieved tables.

    Schema correctness on the predicted SQL is a different check: it uses the
    full catalog. This metric asks only whether retrieval supplied the tables
    the gold statement needs.
    """
    retrieved = {name.lower() for name in retrieved_tables}
    gold_tables = referenced_tables(gold_sql, schema, dialect=dialect)
    return all(name.lower() in retrieved for name in gold_tables)


def execution_match(
    predicted_rows: Sequence[Sequence[object]],
    gold_rows: Sequence[Sequence[object]],
) -> bool:
    """Return whether two result sets contain the same rows.

    Order does not matter. Duplicate rows still have to appear the same
    number of times. This matches the practical definition used for execution
    accuracy: different SQL text can return the same records.
    """
    return Counter(_hashable_rows(predicted_rows)) == Counter(_hashable_rows(gold_rows))


def summarize(scores: Sequence[ExampleScore]) -> dict[str, float | int | None]:
    """Aggregate per-example scores into rates.

    Execution accuracy uses only examples whose gold result could be compared.
    A prediction that does not execute counts as a miss on those examples.
    Retrieval accuracy uses only examples that recorded retrieved tables.
    """
    count = len(scores)
    comparable = [score for score in scores if score.execution_match is not None]
    execution_accuracy = None
    execution_ci = None
    if comparable:
        hits = sum(1 for score in comparable if score.execution_match)
        execution_accuracy = hits / len(comparable)
        execution_ci = wilson_interval(hits, len(comparable))
    retrieval_flags = [
        score.retrieval_covered
        for score in scores
        if score.retrieval_covered is not None
    ]
    return {
        "examples": count,
        "syntax_validity": _rate([score.syntax_valid for score in scores]),
        "schema_correctness": _rate([score.schema_correct for score in scores]),
        "exact_match_accuracy": _rate([score.exact_match for score in scores]),
        "execution_accuracy": execution_accuracy,
        "execution_accuracy_ci95": execution_ci,
        "execution_success_rate": _rate([score.execution_success for score in scores]),
        "retrieval_accuracy": _rate(retrieval_flags),
        "executed_examples": len(comparable),
        "retrieval_examples": len(retrieval_flags),
    }


def wilson_interval(
    successes: int,
    trials: int,
    *,
    z: float = 1.96,
) -> dict[str, float] | None:
    """Return a Wilson score 95% confidence interval for a binomial rate.

    Args:
        successes: Number of positive outcomes.
        trials: Number of trials.
        z: Normal quantile. ``1.96`` is approximately 95%.

    Returns:
        ``low`` and ``high`` bounds, or ``None`` when ``trials`` is 0.
    """
    if trials <= 0:
        return None
    phat = successes / trials
    denominator = 1.0 + z * z / trials
    center = phat + z * z / (2.0 * trials)
    margin = z * ((phat * (1.0 - phat) + z * z / (4.0 * trials)) / trials) ** 0.5
    return {
        "low": (center - margin) / denominator,
        "high": (center + margin) / denominator,
    }

def _rate(flags: Sequence[bool]) -> float | None:
    if not flags:
        return None
    return sum(1 for flag in flags if flag) / len(flags)


def _hashable_rows(rows: Sequence[Sequence[object]]) -> list[tuple[object, ...]]:
    return [tuple(row) for row in rows]
