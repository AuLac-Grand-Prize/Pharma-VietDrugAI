"""Shared offline test fixtures: env vars, fake Redis, mocked Neo4j, TestClient.

Everything here keeps the suite fully offline — no live Neo4j, Redis, Postgres
or torch. Required settings env vars are seeded so ``get_settings()`` (called by
the app lifespan) succeeds without ever connecting to anything.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# --- Settings env --------------------------------------------------------------
@pytest.fixture(autouse=True, scope="session")
def _seed_settings_env() -> None:
    """Seed dummy settings so `get_settings()` works without live services.

    None of these endpoints are ever dialled: the Neo4j driver is constructed
    lazily and the route's service dependency is overridden in API tests.
    """
    import os

    defaults = {
        "POSTGRES_DSN": "postgresql+asyncpg://u:p@localhost:5432/test",
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "test-password",
        "REDIS_URL": "redis://localhost:6379/0",
        "INTERNAL_API_TOKEN": "test-token",
        "MODEL_CHECKPOINT": "runs/does-not-exist.ckpt",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    # Drop any cached Settings so the seeded env is picked up.
    from vietdrugai.core.config import get_settings

    get_settings.cache_clear()


# --- Fixture data --------------------------------------------------------------
def load_pairs() -> list[dict[str, Any]]:
    """Load the committed labelled interaction fixture set."""
    raw = json.loads((FIXTURES_DIR / "interaction_pairs.json").read_text(encoding="utf-8"))
    return list(raw["pairs"])


@pytest.fixture
def labelled_pairs() -> list[dict[str, Any]]:
    return load_pairs()


# --- Mocked Neo4j driver -------------------------------------------------------
class _FakeAsyncResult:
    """Async-iterable result yielding records whose `.data()` returns a dict."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def __aiter__(self) -> _FakeAsyncResult:
        self._it = iter(self._rows)
        return self

    async def __anext__(self) -> Any:
        try:
            row = next(self._it)
        except StopIteration as exc:
            raise StopAsyncIteration from exc
        record = MagicMock()
        record.data.return_value = row
        return record


def make_mock_neo4j_driver(rows: list[dict[str, Any]]) -> tuple[Any, AsyncMock]:
    """Build a mocked async Neo4j driver returning ``rows`` from ``session.run``.

    Returns ``(driver, session_run_mock)`` so tests can assert how ``session.run``
    was called (query text, bound parameters, call count).
    """
    session = AsyncMock()
    run_mock = AsyncMock(return_value=_FakeAsyncResult(rows))
    session.run = run_mock

    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=session)
    session_cm.__aexit__ = AsyncMock(return_value=False)

    driver = MagicMock()
    driver.session = MagicMock(return_value=session_cm)
    driver.close = AsyncMock()
    return driver, run_mock


@pytest.fixture
def mock_neo4j_driver() -> Any:
    """Factory fixture: `mock_neo4j_driver(rows) -> (driver, run_mock)`."""
    return make_mock_neo4j_driver


# --- Fake async Redis ----------------------------------------------------------
class FakeAsyncRedis:
    """Minimal async Redis double recording calls for hit/miss assertions."""

    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self.store: dict[str, str] = dict(initial or {})
        self.get_calls: list[str] = []
        self.set_calls: list[tuple[str, str, int | None]] = []

    async def get(self, key: str) -> str | None:
        self.get_calls.append(key)
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.set_calls.append((key, value, ex))
        self.store[key] = value

    async def aclose(self) -> None:  # pragma: no cover - parity only
        return None


@pytest.fixture
def fake_redis() -> FakeAsyncRedis:
    return FakeAsyncRedis()
