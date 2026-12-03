"""HTTP API for schema inspection, SQL execution, and question answering."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from analytics_copilot import __version__
from analytics_copilot.api.schemas import (
    ExecuteRequest,
    QueryRequest,
    QueryResponse,
    SchemaResponse,
)
from analytics_copilot.config import Settings, dialect_name, redact_database_url
from analytics_copilot.domain.seed import ensure_sample_database
from analytics_copilot.generation.fewshot import FewShotStore
from analytics_copilot.generation.hf import HuggingFaceSqlGenerator
from analytics_copilot.generation.prompt import SqlGenerator
from analytics_copilot.pipeline import CopilotResponse, ExecutionLimits, answer_question, run_sql
from analytics_copilot.schema_retrieval.catalog import load_schema, render_ddl
from analytics_copilot.schema_retrieval.retrieve import retrieve_relevant_schema
from analytics_copilot.sql.execute import create_readonly_engine


def create_app(
    settings: Settings | None = None,
    generator: SqlGenerator | None = None,
) -> FastAPI:
    """Build the API.

    Args:
        settings: Overrides environment settings. Used by tests.
        generator: SQL generator. When omitted, a model is constructed only
            if ``settings.load_model`` is true. Otherwise ``/query`` reports
            that generation is unavailable and ``/execute`` still runs.

    Returns:
        A FastAPI application.
    """
    settings = settings or Settings()
    if generator is None and settings.load_model:
        generator = HuggingFaceSqlGenerator(
            model_name=settings.model_name,
            adapter_path=settings.adapter_path,
            offload_dir=settings.model_offload_dir,
            cpu_memory_limit=settings.model_cpu_memory_limit,
        )
    limits = ExecutionLimits(
        timeout_seconds=settings.query_timeout_seconds,
        max_rows=settings.max_result_rows,
        schema_table_limit=settings.schema_table_limit,
        few_shot_limit=settings.few_shot_limit,
    )
    few_shot_store = None
    if settings.few_shot_path and settings.few_shot_limit > 0:
        few_shot_store = FewShotStore.from_jsonl(
            settings.few_shot_path,
            allowed_splits={"train", "validation"},
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ensure_sample_database(settings.database_url)
        yield

    app = FastAPI(
        title="Domain-Specific Analytics Copilot",
        version=__version__,
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "model_enabled": generator is not None,
            "model_name": settings.model_name if generator is not None else None,
            "adapter_path": settings.adapter_path if generator is not None else None,
            "post_generation_rules": generator is not None,
            "database": redact_database_url(settings.database_url),
        }

    @app.get("/schema", response_model=SchemaResponse)
    def schema(question: str | None = None) -> SchemaResponse:
        engine = create_readonly_engine(settings.database_url)
        try:
            catalog = load_schema(engine)
        finally:
            engine.dispose()
        if question:
            catalog = retrieve_relevant_schema(
                catalog,
                question,
                limit=limits.schema_table_limit,
            )
        return SchemaResponse(
            tables=[
                {
                    "name": table.name,
                    "columns": [
                        {
                            "name": column.name,
                            "data_type": column.data_type,
                            "nullable": column.nullable,
                            "primary_key": column.primary_key,
                        }
                        for column in table.columns
                    ],
                    "foreign_keys": [
                        {
                            "columns": list(foreign_key.columns),
                            "referred_table": foreign_key.referred_table,
                            "referred_columns": list(foreign_key.referred_columns),
                        }
                        for foreign_key in table.foreign_keys
                    ],
                }
                for table in catalog.tables
            ],
            ddl=render_ddl(catalog),
        )

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        if generator is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "SQL generation is disabled. Set LOAD_MODEL=true to load "
                    "the configured model, or POST /execute with a SQL statement."
                ),
            )
        result = answer_question(
            settings.database_url,
            request.question,
            generator,
            dialect=dialect_name(settings.database_url),
            limits=limits,
            parameters=request.parameters,
            few_shot_store=few_shot_store,
            schema_id="infrastructure_monitoring",
        )
        return _response(result)

    @app.post("/execute", response_model=QueryResponse)
    def execute(request: ExecuteRequest) -> QueryResponse:
        result = run_sql(
            settings.database_url,
            request.sql,
            dialect=dialect_name(settings.database_url),
            limits=limits,
            parameters=request.parameters,
        )
        return _response(result)

    return app


def _response(result: CopilotResponse) -> QueryResponse:
    return QueryResponse(
        question=result.question,
        schema_ddl=result.schema_ddl,
        sql=result.sql,
        status=result.status,
        errors=list(result.errors),
        columns=list(result.columns),
        rows=[list(row) for row in result.rows],
        truncated=result.truncated,
        explanation=result.explanation,
        chart=result.chart,
        retrieved_tables=list(result.retrieved_tables),
        repaired=result.repaired,
        few_shot_count=result.few_shot_count,
    )


app = create_app()
