"""Runtime settings for the API process.

Training scripts do not read this module. Model weights stay out of the
query path unless ``load_model`` is turned on.
"""

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine.url import make_url


class Settings(BaseSettings):
    """Configuration loaded from the environment or a local ``.env`` file."""

    database_url: str = "sqlite:///data/infrastructure.db"
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    adapter_path: str | None = None
    model_offload_dir: str | None = None
    model_cpu_memory_limit: str = "3GiB"
    load_model: bool = False
    query_timeout_seconds: float = 5.0
    max_result_rows: int = 200
    schema_table_limit: int = 4
    few_shot_path: str | None = "data/infrastructure_examples.jsonl"
    few_shot_limit: int = 3

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("adapter_path", mode="before")
    @classmethod
    def empty_adapter_path(cls, value: object) -> object:
        if value == "":
            return None
        return value

    @field_validator("model_offload_dir", mode="before")
    @classmethod
    def empty_offload_dir(cls, value: object) -> object:
        if value == "":
            return None
        return value

    @field_validator("few_shot_path", mode="before")
    @classmethod
    def empty_few_shot_path(cls, value: object) -> object:
        if value == "":
            return None
        return value


def dialect_name(database_url: str) -> str:
    """Return the sqlglot dialect for a SQLAlchemy URL.

    Args:
        database_url: SQLAlchemy database URL.

    Returns:
        ``sqlite`` or ``postgres``.

    Raises:
        ValueError: The backend is not supported.
    """
    backend = make_url(database_url).get_backend_name()
    if backend == "sqlite":
        return "sqlite"
    if backend == "postgresql":
        return "postgres"
    raise ValueError(f"Unsupported database backend: {backend}")


def redact_database_url(database_url: str) -> str:
    """Return a database URL with the password removed."""
    return make_url(database_url).render_as_string(hide_password=True)
