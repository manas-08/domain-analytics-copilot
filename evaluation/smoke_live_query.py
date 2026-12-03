"""One-shot live smoke: load configured model/adapter and answer one question.

Does not start Streamlit. Prints /health-equivalent fields and one /query path
result so CPU runs can be verified without a browser.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

from analytics_copilot.config import Settings, dialect_name
from analytics_copilot.domain.seed import ensure_sample_database
from analytics_copilot.generation.fewshot import FewShotStore
from analytics_copilot.generation.hf import HuggingFaceSqlGenerator
from analytics_copilot.pipeline import ExecutionLimits, answer_question


def main() -> None:
    settings = Settings()
    ensure_sample_database(settings.database_url, now=datetime(2026, 10, 30, 12, 0, 0))
    if not settings.load_model:
        raise SystemExit("Set LOAD_MODEL=true before running this smoke script.")
    adapter = settings.adapter_path
    if adapter and not os.path.exists(adapter):
        raise SystemExit(f"Adapter path missing: {adapter}")
    generator = HuggingFaceSqlGenerator(
        model_name=settings.model_name,
        adapter_path=settings.adapter_path,
        offload_dir=settings.model_offload_dir,
        cpu_memory_limit=settings.model_cpu_memory_limit,
    )
    few_shot = None
    if settings.few_shot_path:
        few_shot = FewShotStore.from_jsonl(
            settings.few_shot_path,
            allowed_splits={"train", "validation"},
        )
    question = os.environ.get(
        "SMOKE_QUESTION",
        "Which servers have at least one open incident?",
    )
    response = answer_question(
        settings.database_url,
        question,
        generator,
        dialect=dialect_name(settings.database_url),
        limits=ExecutionLimits(
            timeout_seconds=settings.query_timeout_seconds,
            max_rows=settings.max_result_rows,
            schema_table_limit=settings.schema_table_limit,
            few_shot_limit=settings.few_shot_limit,
        ),
        now=datetime(2026, 10, 30, 12, 0, 0),
        few_shot_store=few_shot,
        schema_id="infrastructure_monitoring",
    )
    payload = {
        "model_name": settings.model_name,
        "adapter_path": settings.adapter_path,
        "question": question,
        "status": response.status,
        "sql": response.sql,
        "retrieved_tables": list(response.retrieved_tables),
        "few_shot_count": response.few_shot_count,
        "errors": list(response.errors),
        "columns": list(response.columns),
        "rows": [list(row) for row in response.rows[:10]],
        "explanation": response.explanation,
    }
    print(json.dumps(payload, indent=2))
    if response.status != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
