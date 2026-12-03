"""Load and render relational schema metadata.

The language model is not involved. Callers pass an engine, and this module
returns the tables, columns, keys, and foreign keys SQLAlchemy can see.
"""

from __future__ import annotations

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine


class ColumnInfo:
    """One column in a reflected table."""

    def __init__(
        self,
        name: str,
        data_type: str,
        *,
        nullable: bool,
        primary_key: bool,
    ) -> None:
        self.name = name
        self.data_type = data_type
        self.nullable = nullable
        self.primary_key = primary_key


class ForeignKeyInfo:
    """A foreign key from one reflected table to another."""

    def __init__(
        self,
        columns: tuple[str, ...],
        referred_table: str,
        referred_columns: tuple[str, ...],
    ) -> None:
        self.columns = columns
        self.referred_table = referred_table
        self.referred_columns = referred_columns


class TableInfo:
    """One reflected table."""

    def __init__(
        self,
        name: str,
        columns: tuple[ColumnInfo, ...],
        foreign_keys: tuple[ForeignKeyInfo, ...],
    ) -> None:
        self.name = name
        self.columns = columns
        self.foreign_keys = foreign_keys

    def column(self, name: str) -> ColumnInfo | None:
        key = name.lower()
        for item in self.columns:
            if item.name.lower() == key:
                return item
        return None


class DatabaseSchema:
    """Tables visible on one database connection."""

    def __init__(self, tables: tuple[TableInfo, ...]) -> None:
        self.tables = tables

    def table(self, name: str) -> TableInfo | None:
        key = name.lower()
        for item in self.tables:
            if item.name.lower() == key:
                return item
        return None


def load_schema(engine: Engine) -> DatabaseSchema:
    """Reflect tables, columns, primary keys, and foreign keys.

    Args:
        engine: Database connection. A read-only engine is sufficient.

    Returns:
        The schema currently stored in the database.
    """
    inspector = inspect(engine)
    tables: list[TableInfo] = []
    for table_name in inspector.get_table_names():
        primary_key = inspector.get_pk_constraint(table_name)
        primary_columns = set(primary_key.get("constrained_columns") or [])
        columns = tuple(
            ColumnInfo(
                name=column["name"],
                data_type=str(column["type"]),
                nullable=bool(column["nullable"]),
                primary_key=column["name"] in primary_columns,
            )
            for column in inspector.get_columns(table_name)
        )
        foreign_keys = tuple(
            ForeignKeyInfo(
                columns=tuple(item["constrained_columns"]),
                referred_table=item["referred_table"],
                referred_columns=tuple(item["referred_columns"] or ()),
            )
            for item in inspector.get_foreign_keys(table_name)
        )
        tables.append(TableInfo(table_name, columns, foreign_keys))
    return DatabaseSchema(tuple(tables))


def render_ddl(schema: DatabaseSchema) -> str:
    """Render reflected tables as CREATE TABLE statements.

    Args:
        schema: Tables to show to a model or a person.

    Returns:
        SQL text. Table order follows ``schema.tables``.
    """
    statements = [_render_table(table) for table in schema.tables]
    return "\n\n".join(statements)


def render_schema_prompt(
    schema: DatabaseSchema,
    engine: Engine | None = None,
    *,
    sample_limit: int = 8,
) -> str:
    """Render DDL plus optional example values from the live database.

    Args:
        schema: Tables to show (usually the retrieved subset).
        engine: When set, distinct values for low-cardinality text-like
            columns are appended as comments. Training can keep using
            ``render_ddl`` alone so the training contract stays stable.
        sample_limit: Maximum distinct values per column.

    Returns:
        Prompt schema text. CREATE TABLE statements come first.
    """
    ddl = render_ddl(schema)
    if engine is None or sample_limit <= 0:
        return ddl
    notes = sample_value_notes(engine, schema, limit=sample_limit)
    if not notes:
        return ddl
    return f"{ddl}\n\n{notes}"


def sample_value_notes(
    engine: Engine,
    schema: DatabaseSchema,
    *,
    limit: int = 8,
) -> str:
    """Return comment lines with example values for text-like columns."""
    lines: list[str] = []
    with engine.connect() as connection:
        for table in schema.tables:
            for column in table.columns:
                if column.primary_key or not _is_text_like(column.data_type):
                    continue
                values = _distinct_values(
                    connection,
                    table.name,
                    column.name,
                    limit=limit,
                )
                if not values:
                    continue
                rendered = ", ".join(_sql_literal(value) for value in values)
                lines.append(f"-- {table.name}.{column.name} example values: {rendered}")
    return "\n".join(lines)


def _is_text_like(data_type: str) -> bool:
    lowered = data_type.lower()
    return any(
        token in lowered
        for token in ("char", "text", "string", "varchar", "nvarchar", "clob")
    )


def _distinct_values(connection, table: str, column: str, *, limit: int) -> list[object]:
    # Identifiers come from reflection, not user input.
    statement = text(
        f'SELECT DISTINCT "{column}" AS value FROM "{table}" '
        f'WHERE "{column}" IS NOT NULL LIMIT :limit'
    )
    try:
        rows = connection.execute(statement, {"limit": limit}).fetchall()
    except Exception:
        return []
    values: list[object] = []
    for row in rows:
        value = row[0]
        if isinstance(value, (bytes, bytearray)):
            continue
        text_value = str(value)
        if len(text_value) > 64:
            continue
        values.append(text_value)
    return values


def _sql_literal(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _render_table(table: TableInfo) -> str:
    lines: list[str] = []
    for column in table.columns:
        piece = f"  {column.name} {column.data_type}"
        if column.primary_key:
            piece += " PRIMARY KEY"
        elif not column.nullable:
            piece += " NOT NULL"
        lines.append(piece)
    for foreign_key in table.foreign_keys:
        columns = ", ".join(foreign_key.columns)
        referred = ", ".join(foreign_key.referred_columns)
        lines.append(
            f"  FOREIGN KEY ({columns}) REFERENCES "
            f"{foreign_key.referred_table} ({referred})"
        )
    body = ",\n".join(lines)
    return f"CREATE TABLE {table.name} (\n{body}\n);"
