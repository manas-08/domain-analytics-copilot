"""Parse and reject SQL that is unsafe to run or does not match the schema.

Schema checks use the full database catalog. They do not use the smaller
table list that was shown to the language model.
"""

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from analytics_copilot.schema_retrieval.catalog import DatabaseSchema

_READ_ONLY_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)
_FORBIDDEN_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Command",
    "Merge",
    "TruncateTable",
    "Copy",
)
_FORBIDDEN_TYPES = tuple(
    kind
    for name in _FORBIDDEN_NAMES
    if isinstance(kind := getattr(exp, name, None), type)
)
_BLOCKED_FUNCTIONS = frozenset(
    {
        "load_extension",
        "readfile",
        "writefile",
        "edit",
    }
)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of checking one SQL string against the live schema."""

    accepted: bool
    sql: str | None
    errors: tuple[str, ...]
    parameter_names: tuple[str, ...]


def validate_sql(
    sql: str,
    schema: DatabaseSchema,
    *,
    dialect: str = "sqlite",
) -> ValidationResult:
    """Check syntax, read-only policy, and schema references.

    Args:
        sql: Candidate statement.
        schema: Full database schema.
        dialect: sqlglot dialect, such as ``sqlite`` or ``postgres``.

    Returns:
        An accepted result, or the reasons the statement was rejected.
        The SQL text is the original statement, not a rewritten one, so
        named parameters stay intact.
    """
    parsed = _parse_one(sql, dialect)
    if isinstance(parsed, str):
        return ValidationResult(False, None, (parsed,), ())
    expression = parsed
    errors = _policy_errors(expression)
    errors.extend(_schema_errors(expression, schema))
    if errors:
        return ValidationResult(False, sql.strip(), tuple(_unique(errors)), ())
    return ValidationResult(
        True,
        sql.strip(),
        (),
        _parameter_names(expression),
    )


def is_read_only_sql(sql: str, *, dialect: str = "sqlite") -> bool:
    """Return whether ``sql`` is one read-only statement.

    This check does not look at a database schema. Dataset cleaning uses it
    before any database is involved.
    """
    parsed = _parse_one(sql, dialect)
    if isinstance(parsed, str):
        return False
    return not _policy_errors(parsed)


def schema_error_messages(
    sql: str,
    schema: DatabaseSchema,
    *,
    dialect: str = "sqlite",
) -> tuple[str, ...]:
    """Return schema-reference problems for ``sql``.

    Syntax failures are reported as errors too. Read-only policy is not
    applied, so a destructive statement can still be schema-correct when
    its table names exist.
    """
    parsed = _parse_one(sql, dialect)
    if isinstance(parsed, str):
        return (parsed,)
    return tuple(_schema_errors(parsed, schema))


def normalized_sql(sql: str, *, dialect: str = "sqlite") -> str | None:
    """Return a formatted statement, or None when ``sql`` does not parse."""
    try:
        expression = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None
    return expression.sql(dialect=dialect, normalize=True)


def _parse_one(sql: str, dialect: str) -> exp.Expression | str:
    if not sql or not sql.strip():
        return "SQL is empty."
    try:
        statements = [item for item in sqlglot.parse(sql, read=dialect) if item is not None]
    except SqlglotError as exc:
        return f"SQL syntax error: {exc}"
    if len(statements) != 1:
        return "Only one SQL statement is allowed."
    return statements[0]


def _policy_errors(expression: exp.Expression) -> list[str]:
    if not isinstance(expression, _READ_ONLY_ROOTS):
        return ["Only read-only SELECT queries are allowed."]
    errors: list[str] = []
    for node in expression.walk():
        if isinstance(node, _FORBIDDEN_TYPES) or isinstance(node, exp.Into):
            errors.append(f"Forbidden SQL operation: {node.__class__.__name__}.")
        elif isinstance(node, exp.Func):
            function_name = (node.name or "").lower()
            if function_name in _BLOCKED_FUNCTIONS:
                errors.append(f"Function '{function_name}' is not allowed.")
    return _unique(errors)


def _schema_errors(expression: exp.Expression, schema: DatabaseSchema) -> list[str]:
    errors: list[str] = []
    cte_names = {
        node.alias.lower()
        for node in expression.walk()
        if isinstance(node, exp.CTE) and node.alias
    }
    alias_to_table: dict[str, str] = {}
    reported_tables: set[str] = set()
    for node in expression.walk():
        if not isinstance(node, exp.Table) or not node.name:
            continue
        alias = (node.alias or node.name).lower()
        alias_to_table[alias] = node.name
        alias_to_table[node.name.lower()] = node.name
        if node.name.lower() in cte_names:
            continue
        if schema.table(node.name) is None and node.name.lower() not in reported_tables:
            errors.append(f"Unknown table '{node.name}'.")
            reported_tables.add(node.name.lower())

    alias_names: set[str] = set()
    alias_target_ids: set[int] = set()
    for node in expression.walk():
        if isinstance(node, exp.Alias) and node.alias:
            alias_names.add(node.alias.lower())
            if isinstance(node.this, exp.Column):
                alias_target_ids.add(id(node.this))

    reported_columns: set[str] = set()
    for node in expression.walk():
        if not isinstance(node, exp.Column) or isinstance(node.this, exp.Star):
            continue
        column_name = node.name
        if not column_name:
            continue
        qualifier = (node.table or "").lower()
        if qualifier:
            _check_qualified_column(
                node,
                qualifier,
                column_name,
                alias_to_table,
                cte_names,
                schema,
                errors,
                reported_columns,
            )
            continue
        if id(node) not in alias_target_ids and column_name.lower() in alias_names:
            continue
        if _column_on_physical_table(column_name, alias_to_table, cte_names, schema):
            continue
        physical = [
            name for name in alias_to_table.values() if name.lower() not in cte_names
        ]
        if not physical:
            continue
        message = f"Unknown column '{column_name}'."
        if message not in reported_columns:
            errors.append(message)
            reported_columns.add(message)
    return errors


def _check_qualified_column(
    node: exp.Column,
    qualifier: str,
    column_name: str,
    alias_to_table: dict[str, str],
    cte_names: set[str],
    schema: DatabaseSchema,
    errors: list[str],
    reported_columns: set[str],
) -> None:
    if qualifier not in alias_to_table:
        message = f"Unknown table alias '{node.table}'."
        if message not in reported_columns:
            errors.append(message)
            reported_columns.add(message)
        return
    physical = alias_to_table[qualifier]
    if physical.lower() in cte_names or schema.table(physical) is None:
        return
    table = schema.table(physical)
    if table is not None and table.column(column_name) is None:
        message = f"Unknown column '{physical}.{column_name}'."
        if message not in reported_columns:
            errors.append(message)
            reported_columns.add(message)


def _column_on_physical_table(
    column_name: str,
    alias_to_table: dict[str, str],
    cte_names: set[str],
    schema: DatabaseSchema,
) -> bool:
    seen: set[str] = set()
    for physical in alias_to_table.values():
        key = physical.lower()
        if key in seen or key in cte_names:
            continue
        seen.add(key)
        table = schema.table(physical)
        if table is not None and table.column(column_name) is not None:
            return True
    return False


def _parameter_names(expression: exp.Expression) -> tuple[str, ...]:
    names: list[str] = []
    seen: set[str] = set()
    for node in expression.walk():
        if not isinstance(node, (exp.Placeholder, exp.Parameter)):
            continue
        name = node.name
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return tuple(names)


def _unique(messages: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for message in messages:
        if message not in seen:
            seen.add(message)
            unique.append(message)
    return unique
