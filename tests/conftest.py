"""Shared fixtures for the sample monitoring database."""

from datetime import datetime

import pytest
from sqlalchemy import create_engine

from analytics_copilot.domain.seed import seed_database

FIXED_NOW = datetime(2026, 10, 30, 12, 0, 0)


@pytest.fixture
def database_url(tmp_path):
    path = tmp_path / "infrastructure.db"
    url = f"sqlite:///{path.as_posix()}"
    engine = create_engine(url)
    seed_database(engine, now=FIXED_NOW)
    engine.dispose()
    return url
