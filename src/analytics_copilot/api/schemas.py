"""Request and response models for the analytics API."""

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """A natural-language question."""

    question: str = Field(min_length=1)
    parameters: dict[str, str | int | float] = Field(default_factory=dict)


class ExecuteRequest(BaseModel):
    """A SQL statement to validate and run."""

    sql: str = Field(min_length=1)
    parameters: dict[str, str | int | float] = Field(default_factory=dict)


class ColumnModel(BaseModel):
    name: str
    data_type: str
    nullable: bool
    primary_key: bool


class ForeignKeyModel(BaseModel):
    columns: list[str]
    referred_table: str
    referred_columns: list[str]


class TableModel(BaseModel):
    name: str
    columns: list[ColumnModel]
    foreign_keys: list[ForeignKeyModel]


class SchemaResponse(BaseModel):
    """Reflected tables, optionally reduced to a question."""

    tables: list[TableModel]
    ddl: str


class QueryResponse(BaseModel):
    """Result of question answering or direct execution."""

    question: str
    schema_ddl: str
    sql: str | None
    status: str
    errors: list[str]
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool
    explanation: str
    chart: dict[str, Any] | None
    retrieved_tables: list[str] = Field(default_factory=list)
    repaired: bool = False
    few_shot_count: int = 0
