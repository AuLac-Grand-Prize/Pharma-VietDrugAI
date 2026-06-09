"""Cache abstraction for knowledge-graph interaction lookups.

Provides an async cache interface with two implementations:

* :class:`InMemoryCache` — a dependency-free fake used in tests and as a safe
  default. It mimics the subset of the async Redis client surface that
  :class:`~vietdrugai.graph.knowledge_graph.KnowledgeGraph` relies on
  (``get`` / ``set`` with an optional TTL).
* :class:`RedisCache` — a thin wrapper that lazily imports ``redis`` only when
  constructed, so importing this module (and running the offline test-suite)
  never requires the ``redis`` package or a live Redis server.

The cache stores the JSON-serialised list of interaction edges keyed by the
*normalised* (order-independent) drug pair, so ``(A, B)`` and ``(B, A)`` share
one entry — consistent with the bidirectional graph lookup.
"""

from __future__ import annotations

import json
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "InMemoryCache",
    "InteractionCache",
    "RedisCache",
    "decode_edges",
    "encode_edges",
    "make_pair_key",
]


def make_pair_key(drug_a: str, drug_b: str) -> str:
    """Return an order-independent cache key for a drug pair.

    Drug names are lower-cased and stripped so ``"Warfarin"`` and ``" warfarin "``
    map to the same key, and the pair is sorted so ``(a, b)`` and ``(b, a)``
    collide on a single entry.
    """
    a = drug_a.strip().lower()
    b = drug_b.strip().lower()
    lo, hi = sorted((a, b))
    return f"ddi:{lo}|{hi}"


def encode_edges(edges: list[dict[str, Any]]) -> str:
    """Serialise interaction edges to a compact JSON string for caching."""
    return json.dumps(edges, separators=(",", ":"), ensure_ascii=False, sort_keys=True)


def decode_edges(raw: str | bytes) -> list[dict[str, Any]]:
    """Deserialise a cached JSON payload back into a list of edge dicts."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    value = json.loads(raw)
    if not isinstance(value, list):  # pragma: no cover - defensive
        raise ValueError("cached interaction payload is not a list")
    edges: list[dict[str, Any]] = [dict(item) for item in value]
    return edges


@runtime_checkable
class InteractionCache(Protocol):
    """Minimal async cache surface consumed by the knowledge graph layer."""

    async def get(self, key: str) -> str | bytes | None: ...

    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None: ...


class InMemoryCache:
    """In-process async cache — the dependency-free fake used by tests.

    TTL is accepted for API parity with Redis but not enforced (tests assert on
    the *call*, and an in-process map needs no expiry). It is intentionally tiny
    and has no eviction.
    """

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self._store.get(key)

    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None:
        self._store[key] = value

    def clear(self) -> None:
        self._store.clear()


class RedisCache:
    """Async Redis-backed cache. ``redis`` is imported lazily on construction."""

    def __init__(self, redis_url: str) -> None:
        # Lazy import keeps `redis` out of the default/import path so the offline
        # test-suite runs without the package installed.
        from redis.asyncio import Redis

        self._client = Redis.from_url(redis_url, decode_responses=True)

    @classmethod
    def from_client(cls, client: Any) -> RedisCache:
        """Wrap an already-constructed async Redis client (e.g. a mock)."""
        instance = cls.__new__(cls)
        instance._client = client
        return instance

    async def get(self, key: str) -> str | bytes | None:
        result = await self._client.get(key)
        return result  # type: ignore[no-any-return]

    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None:
        if ttl_seconds is not None:
            await self._client.set(key, value, ex=ttl_seconds)
        else:
            await self._client.set(key, value)

    async def close(self) -> None:
        await self._client.aclose()
