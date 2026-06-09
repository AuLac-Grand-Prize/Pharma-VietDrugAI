"""Async Neo4j access layer for the VN drug-interaction knowledge graph.

Two correctness fixes over the original stub:

1. **Bidirectional lookup.** The Cypher uses an *undirected* relationship
   pattern ``(a)-[r:INTERACTS_WITH]-(b)`` so an interaction stored as ``(A, B)``
   is found regardless of the argument order — ``find_interactions(x, y)`` and
   ``find_interactions(y, x)`` return the same edge set.
2. **Optional Redis cache.** When a cache is injected, the normalised drug pair
   is consulted first; on a miss the graph is queried once and the result is
   stored with ``cache_ttl_seconds``; on a hit the cached value is returned
   *without* touching the Neo4j session.

``neo4j`` is imported lazily inside :meth:`connect` / the driver factory so this
module imports (and the test-suite runs) without the ``neo4j`` package or a live
server. Tests inject a mocked async driver via the ``driver=`` constructor arg.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vietdrugai.graph.cache import (
    InteractionCache,
    decode_edges,
    encode_edges,
    make_pair_key,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from neo4j import AsyncDriver

# Undirected match: the missing arrowhead after `]` makes `(A,B)` and `(B,A)`
# both match a single stored relationship. Drug names are bound parameters
# (`$a` / `$b`) — never string-interpolated — to avoid Cypher injection.
_INTERACTION_QUERY = (
    "MATCH (a:Drug {inn: $a})-[r:INTERACTS_WITH]-(b:Drug {inn: $b}) "
    "RETURN a.inn AS drug_a, b.inn AS drug_b, "
    "r.severity AS severity, r.mechanism AS mechanism, "
    "r.advice AS advice, r.reference AS reference"
)


class KnowledgeGraph:
    """Async wrapper around a Neo4j driver with an optional interaction cache."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        *,
        driver: AsyncDriver | None = None,
        cache: InteractionCache | None = None,
        cache_ttl_seconds: int = 300,
    ) -> None:
        """Build a knowledge graph.

        Either pass connection params (``uri``/``user``/``password``) — the real
        ``neo4j`` driver is created lazily — or inject a pre-built ``driver``
        (e.g. an ``AsyncMock`` in tests). ``cache`` is any object satisfying the
        :class:`~vietdrugai.graph.cache.InteractionCache` protocol.
        """
        self._cache = cache
        self._cache_ttl_seconds = cache_ttl_seconds
        if driver is not None:
            self._driver = driver
        else:
            if uri is None or user is None or password is None:
                raise ValueError("KnowledgeGraph requires either a driver or uri/user/password")
            self._driver = self._make_driver(uri, user, password)

    @staticmethod
    def _make_driver(uri: str, user: str, password: str) -> AsyncDriver:
        # Lazy import: keeps `neo4j` off the import path for offline tests.
        from neo4j import AsyncGraphDatabase

        return AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def close(self) -> None:
        await self._driver.close()

    async def find_interactions(self, drug_a: str, drug_b: str) -> list[dict[str, Any]]:
        """Return interaction edges between two drugs (order-independent).

        Cache flow when a cache is configured:
          * **miss** — ``cache.get`` returns ``None`` → query Neo4j once → store
            the result with ``cache_ttl_seconds`` → return it.
          * **hit** — ``cache.get`` returns a payload → decode and return it
            *without* opening a Neo4j session.
        """
        key = make_pair_key(drug_a, drug_b)

        if self._cache is not None:
            cached: str | bytes | None = await self._cache.get(key)
            if cached is not None:
                decoded: list[dict[str, Any]] = decode_edges(cached)
                return decoded

        edges = await self._query_neo4j(drug_a, drug_b)

        if self._cache is not None:
            await self._cache.set(
                key, encode_edges(edges), ttl_seconds=self._cache_ttl_seconds
            )
        return edges

    async def _query_neo4j(self, drug_a: str, drug_b: str) -> list[dict[str, Any]]:
        async with self._driver.session() as session:
            result = await session.run(_INTERACTION_QUERY, a=drug_a, b=drug_b)
            return [record.data() async for record in result]
