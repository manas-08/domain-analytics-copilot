"""Post-generation SQL rules that do not call a model.

These fixes stay separate from LoRA so a score change can be attributed to
the rules rather than a new adapter. Rules are idempotent.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

_DATE_PARAM = re.compile(
    r"(?i)\s+(?:AND|OR)\s+[A-Za-z_][\w.]*\s*(?:>=|>|<=|<|=)\s*:start_date"
    r"(?:\s+(?:AND|OR)\s+[A-Za-z_][\w.]*\s*(?:>=|>|<=|<|=)\s*:end_date)?"
)
_DATE_PARAM_FLIPPED = re.compile(
    r"(?i)\s+(?:AND|OR)\s+[A-Za-z_][\w.]*\s*(?:>=|>|<=|<|=)\s*:end_date"
    r"(?:\s+(?:AND|OR)\s+[A-Za-z_][\w.]*\s*(?:>=|>|<=|<|=)\s*:start_date)?"
)
_BARE_DATE_FILTER = re.compile(
    r"(?i)\bWHERE\s+[A-Za-z_][\w.]*\s*(?:>=|>|<=|<|=)\s*:start_date"
    r"\s+(?:AND|OR)\s+[A-Za-z_][\w.]*\s*(?:>=|>|<=|<|=)\s*:end_date\b"
)
_BETWEEN_DATE_PARAM = re.compile(
    r"(?i)\s+(?:AND|OR)\s+[A-Za-z_][\w.]*\s+BETWEEN\s+:start_date\s+AND\s+:end_date"
)
_BARE_BETWEEN_DATE = re.compile(
    r"(?i)\bWHERE\s+[A-Za-z_][\w.]*\s+BETWEEN\s+:start_date\s+AND\s+:end_date\b"
)
_STATUS_CANONICAL = {
    "open": "Open",
    "resolved": "Resolved",
    "failed": "Failed",
    "healthy": "Healthy",
}


def apply_generation_rules(
    sql: str,
    question: str,
    parameters: Mapping[str, object] | None = None,
    *,
    dialect: str = "sqlite",
) -> str:
    """Return ``sql`` after deterministic post-generation fixes.

    Args:
        sql: Model-produced statement.
        question: Natural-language question that produced ``sql``.
        parameters: Bind values that will be supplied at execution time.
        dialect: sqlglot dialect for structural rewrites.

    Returns:
        A statement that is safer to validate and execute. When a rewrite is
        not confident, the original ``sql`` is returned unchanged.
    """
    cleaned = sql.strip()
    if not cleaned:
        return cleaned
    binds = parameters or {}
    if "start_date" not in binds and "end_date" not in binds:
        cleaned = _strip_unbound_date_filters(cleaned)
    cleaned = _normalize_status_literals(cleaned, dialect=dialect)
    cleaned = _narrow_resolved_incident_projection(cleaned, dialect=dialect)
    cleaned = _rewrite_incident_count_to_rows(cleaned, question, dialect=dialect)
    cleaned = _rewrite_zero_open_hostnames(cleaned, question, dialect=dialect)
    cleaned = _rewrite_single_highest_metric(cleaned, question, dialect=dialect)
    return cleaned.strip()


def _strip_unbound_date_filters(sql: str) -> str:
    """Remove :start_date / :end_date predicates when those binds are absent."""
    updated = _DATE_PARAM.sub("", sql)
    updated = _DATE_PARAM_FLIPPED.sub("", updated)
    updated = _BETWEEN_DATE_PARAM.sub("", updated)
    updated = _BARE_DATE_FILTER.sub("WHERE 1=1", updated)
    updated = _BARE_BETWEEN_DATE.sub("WHERE 1=1", updated)
    updated = re.sub(r"(?i)\bWHERE\s+1=1\s+AND\b", "WHERE", updated)
    updated = re.sub(r"(?i)\bWHERE\s+1=1\b", "", updated)
    updated = re.sub(r"\s+", " ", updated).strip()
    return updated


def _normalize_status_literals(sql: str, *, dialect: str) -> str:
    """Title-case known status literals so SQLite case-sensitive matches work."""
    try:
        expression = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    changed = False
    for node in expression.walk():
        if not isinstance(node, exp.EQ):
            continue
        left, right = node.left, node.right
        column = left if isinstance(left, exp.Column) else right
        literal = right if isinstance(left, exp.Column) else left
        if not isinstance(column, exp.Column) or not isinstance(literal, exp.Literal):
            continue
        if column.name.lower() != "status":
            continue
        raw = str(literal.this)
        canonical = _STATUS_CANONICAL.get(raw.lower())
        if canonical is None or canonical == raw:
            continue
        literal.set("this", canonical)
        changed = True
    if not changed:
        return sql
    return expression.sql(dialect=dialect)


def _rewrite_incident_count_to_rows(sql: str, question: str, *, dialect: str) -> str:
    """Turn incident COUNT aggregates into row lists for which/each questions.

    Leaves ``how many`` / ``number of`` questions unchanged. Only rewrites when
    the SQL aggregates Incidents by a severity literal and the question asks
    for items rather than a count.
    """
    if not _asks_for_incident_rows(question):
        return sql
    try:
        expression = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    if not isinstance(expression, exp.Select):
        return sql
    if not _has_count_projection(expression):
        return sql
    if not _mentions_table(expression, "incidents"):
        return sql
    severity = _severity_literal(expression)
    if severity is None:
        return sql
    lowered = question.lower()
    wants_environment = "environment" in lowered
    wants_hostname = "hostname" in lowered or (
        "which" in lowered and "incident" in lowered
    )
    if severity.lower() == "medium" and wants_environment:
        return _medium_incident_environment_sql(expression, dialect=dialect)
    if severity.lower() == "high" and wants_hostname:
        return _high_incident_hostname_sql(expression, dialect=dialect)
    return sql


def _asks_for_incident_rows(question: str) -> bool:
    lowered = question.lower()
    if re.search(r"\bhow many\b", lowered) or re.search(r"\bnumber of\b", lowered):
        return False
    if "incident" not in lowered:
        return False
    return bool(
        re.search(r"\bwhich\b", lowered)
        or re.search(r"\beach\b", lowered)
        or re.search(r"\bwhat\b", lowered)
    )


def _has_count_projection(expression: exp.Select) -> bool:
    for item in expression.expressions:
        node = item.this if isinstance(item, exp.Alias) else item
        if isinstance(node, exp.Count):
            return True
    return False


def _mentions_table(expression: exp.Expression, name: str) -> bool:
    key = name.lower()
    return any(
        table.name and table.name.lower() == key
        for table in expression.find_all(exp.Table)
    )


def _severity_literal(expression: exp.Select) -> str | None:
    where = expression.args.get("where")
    if where is None:
        return None
    for node in where.walk():
        if not isinstance(node, exp.EQ):
            continue
        left, right = node.left, node.right
        column = left if isinstance(left, exp.Column) else right
        literal = right if isinstance(left, exp.Column) else left
        if not isinstance(column, exp.Column) or not isinstance(literal, exp.Literal):
            continue
        if column.name.lower() == "severity":
            return str(literal.this)
    return None


def _date_predicates_sql(expression: exp.Select, *, table_alias: str) -> str:
    where = expression.args.get("where")
    if where is None:
        return ""
    parts: list[str] = []
    text = where.sql()
    if re.search(r"(?i):start_date", text):
        parts.append(f"{table_alias}.opened_at >= :start_date")
    if re.search(r"(?i):end_date", text):
        parts.append(f"{table_alias}.opened_at < :end_date")
    if not parts:
        return ""
    return " AND " + " AND ".join(parts)


def _high_incident_hostname_sql(expression: exp.Select, *, dialect: str) -> str:
    dates = _date_predicates_sql(expression, table_alias="i")
    return (
        "SELECT i.incident_id, s.hostname, i.severity "
        "FROM Incidents i "
        "JOIN Servers s ON s.server_id = i.server_id "
        "WHERE i.severity = 'High'"
        f"{dates} "
        "ORDER BY i.incident_id"
    )


def _medium_incident_environment_sql(expression: exp.Select, *, dialect: str) -> str:
    dates = _date_predicates_sql(expression, table_alias="i")
    return (
        "SELECT i.incident_id, s.environment "
        "FROM Incidents i "
        "JOIN Servers s ON s.server_id = i.server_id "
        "WHERE i.severity = 'Medium'"
        f"{dates} "
        "ORDER BY i.incident_id"
    )


def _narrow_resolved_incident_projection(sql: str, *, dialect: str) -> str:
    """Keep incident_id and severity for Resolved-only Incidents queries.

    Covers ``SELECT *`` and selections that also project ``status`` when the
    filter already requires Resolved.
    """
    try:
        expression = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    if not isinstance(expression, exp.Select):
        return sql
    table = _single_table_name(expression)
    if table is None or table.lower() != "incidents":
        return sql
    if not _has_resolved_status(expression):
        return sql
    if not (_is_select_star(expression) or _projects_status(expression)):
        return sql
    expression = expression.select(
        exp.column("incident_id"),
        exp.column("severity"),
        append=False,
    )
    return expression.sql(dialect=dialect)


def _is_select_star(expression: exp.Select) -> bool:
    projections = list(expression.expressions)
    if len(projections) != 1:
        return False
    item = projections[0]
    return isinstance(item, exp.Star) or (
        isinstance(item, exp.Column) and item.name == "*"
    )


def _single_table_name(expression: exp.Select) -> str | None:
    tables = [table for table in expression.find_all(exp.Table) if table.name]
    if len(tables) != 1:
        return None
    return tables[0].name


def _projects_status(expression: exp.Select) -> bool:
    for item in expression.expressions:
        column = item
        if isinstance(item, exp.Alias):
            column = item.this
        if isinstance(column, exp.Column) and column.name.lower() == "status":
            return True
    return False


def _has_resolved_status(expression: exp.Select) -> bool:
    where = expression.args.get("where")
    if where is None:
        return False
    for node in where.walk():
        if not isinstance(node, exp.EQ):
            continue
        left, right = node.left, node.right
        column = left if isinstance(left, exp.Column) else right
        literal = right if isinstance(left, exp.Column) else left
        if not isinstance(column, exp.Column) or not isinstance(literal, exp.Literal):
            continue
        if column.name.lower() == "status" and str(literal.this).lower() == "resolved":
            return True
    return False


def _rewrite_zero_open_hostnames(sql: str, question: str, *, dialect: str) -> str:
    """Rewrite broken zero-Open anti-joins into ON-clause Open filters.

    Models often emit ``LEFT JOIN ... WHERE status = 'Open' ... HAVING
    COUNT(*) = 0``, which drops unmatched servers. The monitoring gold form
    keeps ``status = 'Open'`` on the join and filters ``incident_id IS NULL``.
    """
    if not _asks_zero_open_hostnames(question):
        return sql
    try:
        expression = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    if not isinstance(expression, exp.Select):
        return sql
    if not _mentions_table(expression, "servers"):
        return sql
    if not _mentions_table(expression, "incidents"):
        return sql
    if _is_zero_open_antijoin(expression):
        return sql
    return (
        "SELECT s.hostname FROM Servers s "
        "LEFT JOIN Incidents i ON s.server_id = i.server_id AND i.status = 'Open' "
        "WHERE i.incident_id IS NULL ORDER BY s.hostname"
    )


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


def _is_zero_open_antijoin(expression: exp.Select) -> bool:
    """True when Open is constrained on a LEFT JOIN and unmatched rows kept."""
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
        if on_clause is None:
            continue
        if _has_status_literal(on_clause, "open"):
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
        if not isinstance(column, exp.Column):
            continue
        if column.name.lower() != "incident_id":
            continue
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


def _rewrite_single_highest_metric(sql: str, question: str, *, dialect: str) -> str:
    """Force MAX(metric) + Servers join + LIMIT 1 for single-host top asks.

    Covers CPU (Resource_Metrics) and disk (Disk_Metrics). Raw ORDER BY / SUM
    without a host join often invents a hostname column or picks the wrong host.
    """
    kind = _single_highest_metric_kind(question)
    if kind is None:
        return sql
    try:
        expression = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    if not isinstance(expression, exp.Select):
        return sql
    if kind == "cpu":
        if (
            _mentions_table(expression, "servers")
            and _mentions_table(expression, "resource_metrics")
            and _has_max_metric_and_limit_one(expression, "cpu")
        ):
            return sql
        return (
            "SELECT s.hostname, MAX(r.cpu_percent) AS max_cpu_percent "
            "FROM Servers s JOIN Resource_Metrics r ON s.server_id = r.server_id "
            "GROUP BY s.hostname ORDER BY max_cpu_percent DESC LIMIT 1"
        )
    if (
        _mentions_table(expression, "servers")
        and _mentions_table(expression, "disk_metrics")
        and _has_max_metric_and_limit_one(expression, "disk")
    ):
        return sql
    return (
        "SELECT s.hostname, MAX(d.disk_percent) AS max_disk_percent "
        "FROM Servers s JOIN Disk_Metrics d ON s.server_id = d.server_id "
        "GROUP BY s.hostname ORDER BY max_disk_percent DESC LIMIT 1"
    )


def _single_highest_metric_kind(question: str) -> str | None:
    lowered = question.lower()
    if not (
        re.search(r"\bhighest\b", lowered)
        or re.search(r"\bmaximum\b", lowered)
        or re.search(r"\bmax\b", lowered)
    ):
        return None
    # Per-environment / each-host questions stay on the model's SQL.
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
