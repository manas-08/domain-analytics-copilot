"""Structural intent checks for plausible-but-wrong SQL.

These checks reject statements that parse, reference real tables, and often
execute successfully while answering the wrong question shape. They stay
separate from schema validation so a miss can be attributed to intent rather
than catalog errors. Deterministic rules should rewrite known patterns first;
intent catches leftovers so the pipeline can attempt repair.
"""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError


def intent_errors(sql: str, question: str, *, dialect: str = "sqlite") -> tuple[str, ...]:
    """Return human-readable intent mismatches for ``sql`` vs ``question``.

    Args:
        sql: Candidate statement after generation rules.
        question: Natural-language question.
        dialect: sqlglot dialect.

    Returns:
        Zero or more rejection reasons. An empty tuple means no structural
        intent problem was detected (the SQL may still be wrong).
    """
    cleaned = sql.strip()
    if not cleaned or not question.strip():
        return ()
    try:
        expression = sqlglot.parse_one(cleaned, read=dialect)
    except SqlglotError:
        return ()
    if not isinstance(expression, exp.Select):
        return ()
    errors: list[str] = []
    errors.extend(_zero_open_errors(expression, question))
    errors.extend(_single_highest_metric_errors(expression, question))
    errors.extend(_count_question_errors(expression, question))
    errors.extend(_list_question_count_errors(expression, question))
    return tuple(_unique(errors))


def result_intent_errors(
    question: str,
    columns: tuple[str, ...],
    rows: tuple[tuple[object, ...], ...],
) -> tuple[str, ...]:
    """Flag result shapes that conflict with a clear question intent.

    Args:
        question: Natural-language question.
        columns: Result column names.
        rows: Returned rows.

    Returns:
        Rejection reasons when the result cannot answer the question shape.
    """
    lowered = question.lower().strip()
    if not lowered:
        return ()
    errors: list[str] = []
    if _asks_single_item(lowered) and len(rows) > 1:
        errors.append(
            "The question asks for a single result, but the query returned "
            f"{len(rows)} rows."
        )
    if _asks_how_many(lowered) and not _asks_grouped_breakdown(lowered):
        if len(columns) != 1 or len(rows) != 1:
            errors.append(
                "The question asks for a count, but the result is not a single "
                "numeric value."
            )
        elif rows and not _is_number(rows[0][0]):
            errors.append(
                "The question asks for a count, but the result value is not numeric."
            )
    return tuple(errors)


def _zero_open_errors(expression: exp.Select, question: str) -> list[str]:
    if not _asks_zero_open_hostnames(question):
        return []
    if _is_zero_open_antijoin(expression):
        return []
    if _has_having_count_zero(expression) or _open_status_in_where(expression):
        return [
            "Zero-Open hostname questions need an anti-join with "
            "status = 'Open' on the LEFT JOIN and incident_id IS NULL."
        ]
    return [
        "Zero-Open hostname questions should keep unmatched servers via "
        "LEFT JOIN ... AND status = 'Open' WHERE incident_id IS NULL."
    ]


def _single_highest_metric_errors(expression: exp.Select, question: str) -> list[str]:
    kind = _single_highest_metric_kind(question)
    if kind is None:
        return []
    if kind == "cpu":
        if (
            _mentions_table(expression, "servers")
            and _mentions_table(expression, "resource_metrics")
            and _has_max_metric_and_limit_one(expression, "cpu")
        ):
            return []
        return [
            "Single highest-CPU questions need MAX(cpu_percent), JOIN Servers, "
            "GROUP BY hostname, ORDER BY that maximum, and LIMIT 1."
        ]
    if (
        _mentions_table(expression, "servers")
        and _mentions_table(expression, "disk_metrics")
        and _has_max_metric_and_limit_one(expression, "disk")
    ):
        return []
    return [
        "Single highest-disk questions need MAX(disk_percent), JOIN Servers, "
        "GROUP BY hostname, ORDER BY that maximum, and LIMIT 1."
    ]


def _count_question_errors(expression: exp.Select, question: str) -> list[str]:
    lowered = question.lower()
    if not _asks_how_many(lowered):
        return []
    if _has_count_projection(expression):
        return []
    return ["Count questions should project a COUNT(...) aggregate."]


def _list_question_count_errors(expression: exp.Select, question: str) -> list[str]:
    lowered = question.lower()
    if _asks_how_many(lowered) or _asks_number_of(lowered):
        return []
    if not (
        re.search(r"\bwhich\b", lowered)
        or re.search(r"\blist\b", lowered)
        or re.search(r"\breturn\b", lowered)
        or re.search(r"\bshow\b", lowered)
    ):
        return []
    if "hostname" not in lowered and "server" not in lowered:
        return []
    if not _only_count_star(expression):
        return []
    return [
        "Hostname list questions should return host identifiers, not only COUNT(*)."
    ]


def _asks_zero_open_hostnames(question: str) -> bool:
    lowered = question.lower()
    if "hostname" not in lowered and "server" not in lowered:
        return False
    if "open" not in lowered or "incident" not in lowered:
        return False
    return bool(
        re.search(r"\bzero\b", lowered)
        or re.search(r"\bno\b", lowered)
        or re.search(r"\bwithout\b", lowered)
        or re.search(r"\bnever\b", lowered)
    )


def _single_highest_metric_kind(question: str) -> str | None:
    lowered = question.lower()
    if not (
        re.search(r"\bhighest\b", lowered)
        or re.search(r"\bmaximum\b", lowered)
        or re.search(r"\bmax\b", lowered)
    ):
        return None
    if re.search(r"\beach\b", lowered) or re.search(r"\bper\b", lowered):
        return None
    if re.search(r"\bgrouped by\b", lowered) or re.search(r"\bby environment\b", lowered):
        return None
    if not (
        re.search(r"\bsingle\b", lowered)
        or re.search(r"\bone\b", lowered)
        or re.search(r"\bthe hostname\b", lowered)
        or re.search(r"\bwhich one\b", lowered)
    ):
        return None
    if "disk" in lowered:
        return "disk"
    if "cpu" in lowered:
        return "cpu"
    return None


def _asks_single_highest_cpu(question: str) -> bool:
    return _single_highest_metric_kind(question) == "cpu"


def _mentions_table(expression: exp.Expression, name: str) -> bool:
    key = name.lower()
    return any(
        table.name and table.name.lower() == key
        for table in expression.find_all(exp.Table)
    )


def _has_max_metric_and_limit_one(expression: exp.Select, metric: str) -> bool:
    key = metric.lower()
    has_max = False
    for item in expression.expressions:
        node = item.this if isinstance(item, exp.Alias) else item
        if not isinstance(node, exp.Max):
            continue
        target = node.this
        if isinstance(target, exp.Column) and key in target.name.lower():
            has_max = True
            break
    if not has_max:
        return False
    limit = expression.args.get("limit")
    if limit is None:
        return False
    literal = limit.expression if isinstance(limit, exp.Limit) else limit
    return isinstance(literal, exp.Literal) and str(literal.this) == "1"


def _has_max_cpu_and_limit_one(expression: exp.Select) -> bool:
    return _has_max_metric_and_limit_one(expression, "cpu")


def _asks_how_many(lowered: str) -> bool:
    return bool(re.search(r"\bhow many\b", lowered))


def _asks_number_of(lowered: str) -> bool:
    return bool(re.search(r"\bnumber of\b", lowered))


def _asks_grouped_breakdown(lowered: str) -> bool:
    return bool(
        re.search(r"\beach\b", lowered)
        or re.search(r"\bper\b", lowered)
        or re.search(r"\bgrouped by\b", lowered)
        or re.search(r"\bby severity\b", lowered)
        or re.search(r"\bby environment\b", lowered)
        or re.search(r"\bby status\b", lowered)
    )


def _asks_single_item(lowered: str) -> bool:
    return bool(
        re.search(r"\bsingle\b", lowered)
        or re.search(r"\bwhich one\b", lowered)
        or re.search(r"\bthe hostname with\b", lowered)
        or re.search(r"\bone server\b", lowered)
    )


def _is_zero_open_antijoin(expression: exp.Select) -> bool:
    if not _has_null_incident_id_predicate(expression):
        return False
    for join in expression.find_all(exp.Join):
        if not join.side or join.side.upper() != "LEFT":
            continue
        table = join.this
        if not isinstance(table, exp.Table) or not table.name:
            continue
        if table.name.lower() != "incidents":
            continue
        on_clause = join.args.get("on")
        if on_clause is not None and _has_status_literal(on_clause, "open"):
            return True
    return False


def _has_null_incident_id_predicate(expression: exp.Select) -> bool:
    where = expression.args.get("where")
    if where is None:
        return False
    for node in where.walk():
        if not isinstance(node, exp.Is):
            continue
        column = node.this
        if isinstance(column, exp.Column) and column.name.lower() == "incident_id":
            if isinstance(node.expression, exp.Null):
                return True
    return False


def _has_status_literal(expression: exp.Expression, status: str) -> bool:
    target = status.lower()
    for node in expression.walk():
        if not isinstance(node, exp.EQ):
            continue
        left, right = node.left, node.right
        column = left if isinstance(left, exp.Column) else right
        literal = right if isinstance(left, exp.Column) else left
        if not isinstance(column, exp.Column) or not isinstance(literal, exp.Literal):
            continue
        if column.name.lower() == "status" and str(literal.this).lower() == target:
            return True
    return False


def _has_having_count_zero(expression: exp.Select) -> bool:
    having = expression.args.get("having")
    if having is None:
        return False
    text = having.sql().lower().replace(" ", "")
    return "count(" in text and ("=0" in text or "=0)" in text)


def _open_status_in_where(expression: exp.Select) -> bool:
    where = expression.args.get("where")
    if where is None:
        return False
    return _has_status_literal(where, "open")


def _has_count_projection(expression: exp.Select) -> bool:
    for item in expression.expressions:
        node = item.this if isinstance(item, exp.Alias) else item
        if isinstance(node, exp.Count):
            return True
    return False


def _only_count_star(expression: exp.Select) -> bool:
    projections = list(expression.expressions)
    if len(projections) != 1:
        return False
    node = projections[0].this if isinstance(projections[0], exp.Alias) else projections[0]
    return isinstance(node, exp.Count)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered
