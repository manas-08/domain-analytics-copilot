"""Execute a statement on a read-only database connection.

This module does not approve SQL. The API validates model output before it
gets here. The connection is still opened read-only, so a missed check
cannot insert, update, or delete rows. On PostgreSQL, mixed-case table names
from the live database are quoted so an unquoted name such as ``Servers``
still finds the reflected table.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.exc import SQLAlchemyError


class QueryExecutionError(Exception):
    """The database rejected the statement or the statement timed out."""


@dataclass(frozen=True)
class QueryResult:
    """Rows returned by one statement."""

    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    truncated: bool
    elapsed_ms: float


def create_readonly_engine(database_url: str) -> Engine:
    """Open an engine that the database will not allow to write.

    Args:
        database_url: SQLAlchemy URL. SQLite must point at a file.

    Returns:
        A SQLAlchemy engine.

    Raises:
        ValueError: The URL is missing, in-memory, or uses an unsupported backend.
    """
    url = make_url(database_url)
    backend = url.get_backend_name()
    if backend == "sqlite":
        if not url.database or url.database == ":memory:":
            raise ValueError("Read-only SQLite execution requires a file database.")
        path = Path(url.database).expanduser().resolve()
        return create_engine("sqlite://", creator=lambda: _connect_sqlite_readonly(path))
    if backend == "postgresql":
        engine = create_engine(database_url)

        @event.listens_for(engine, "begin")
        def _read_only(connection) -> None:
            connection.exec_driver_sql("SET TRANSACTION READ ONLY")

        return engine
    raise ValueError(f"Unsupported database backend: {backend}")


def execute_select(
    database_url: str,
    sql: str,
    parameters: dict[str, Any] | None = None,
    *,
    timeout_seconds: float = 5.0,
    max_rows: int = 200,
) -> QueryResult:
    """Run one statement and return at most ``max_rows`` rows.

    Args:
        database_url: SQLAlchemy URL opened in read-only mode.
        sql: Statement to run.
        parameters: Bind values for named parameters such as ``start_date``.
        timeout_seconds: SQLite progress-handler deadline.
        max_rows: Maximum number of rows kept in the result.

    Raises:
        QueryExecutionError: The driver rejected the statement or it timed out.
    """
    engine = create_readonly_engine(database_url)
    try:
        return execute_on_engine(
            engine,
            sql,
            parameters,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
        )
    finally:
        engine.dispose()


def execute_on_engine(
    engine: Engine,
    sql: str,
    parameters: dict[str, Any] | None = None,
    *,
    timeout_seconds: float = 5.0,
    max_rows: int = 200,
) -> QueryResult:
    """Run ``sql`` on an engine the caller already opened."""
    if max_rows < 1:
        raise ValueError("max_rows must be at least 1")
    started = time.perf_counter()
    bound = dict(parameters or {})
    statement = sql
    if engine.dialect.name == "postgresql":
        statement = _quote_mixed_case_tables(sql, _reflected_table_names(engine))
    try:
        with engine.connect() as connection:
            raw = _driver_connection(connection)
            _set_progress_handler(raw, timeout_seconds)
            try:
                result = connection.execute(text(statement), bound)
                fetched = result.fetchmany(max_rows + 1)
                columns = tuple(result.keys())
            finally:
                _set_progress_handler(raw, None)
    except SQLAlchemyError as exc:
        raise _execution_error(exc, timeout_seconds) from exc
    elapsed_ms = (time.perf_counter() - started) * 1000
    truncated = len(fetched) > max_rows
    rows = tuple(tuple(row) for row in fetched[:max_rows])
    return QueryResult(columns, rows, truncated, elapsed_ms)


def _reflected_table_names(engine: Engine) -> dict[str, str]:
    """Map a lowercase table name to the name stored in the database."""
    return {name.lower(): name for name in inspect(engine).get_table_names()}


def _quote_mixed_case_tables(sql: str, table_names: dict[str, str]) -> str:
    """Quote reflected table names that PostgreSQL would otherwise fold.

    Args:
        sql: Statement to run. Named parameters stay in ``:name`` form.
        table_names: Lowercase name to the reflected spelling.

    Returns:
        The original SQL when no mixed-case table is referenced or the
        statement cannot be parsed. Otherwise the same statement with those
        table names double-quoted.
    """
    import sqlglot
    from sqlglot import exp

    try:
        expression = sqlglot.parse_one(sql, read="postgres")
    except sqlglot.errors.ParseError:
        return sql
    changed = False
    for table in expression.find_all(exp.Table):
        identifier = table.this
        if getattr(identifier, "quoted", False):
            continue
        actual = table_names.get(table.name.lower())
        if actual is None or actual == actual.lower():
            continue
        table.set("this", exp.to_identifier(actual, quoted=True))
        changed = True
    if not changed:
        return sql
    # The default dialect keeps SQLAlchemy's ``:name`` binds. The postgres
    # dialect rewrites them to ``%(name)s``, which text() would not bind.
    return expression.sql()


def _connect_sqlite_readonly(path: Path) -> sqlite3.Connection:
    posix = path.as_posix()
    quoted = quote(posix, safe="/:")
    if posix.startswith("/"):
        uri = f"file:{quoted}?mode=ro"
    else:
        uri = f"file:///{quoted}?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


def _driver_connection(connection: Any) -> Any:
    raw = connection.connection
    if hasattr(raw, "driver_connection"):
        return raw.driver_connection
    return raw


def _set_progress_handler(raw: Any, timeout_seconds: float | None) -> None:
    if not hasattr(raw, "set_progress_handler"):
        return
    if timeout_seconds is None:
        raw.set_progress_handler(None, 0)
        return
    deadline = time.perf_counter() + timeout_seconds

    def _handler() -> int:
        if time.perf_counter() >= deadline:
            return 1
        return 0

    raw.set_progress_handler(_handler, 1000)


def _execution_error(exc: SQLAlchemyError, timeout_seconds: float) -> QueryExecutionError:
    message = str(exc.orig) if getattr(exc, "orig", None) is not None else str(exc)
    if "interrupted" in message.lower():
        return QueryExecutionError(
            f"Query exceeded the timeout of {timeout_seconds:g} seconds."
        )
    return QueryExecutionError(message)
