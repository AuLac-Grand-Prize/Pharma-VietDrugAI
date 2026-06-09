"""KnowledgeGraph tests: mocked Neo4j, bidirectional query, Redis cache."""

from __future__ import annotations

from typing import Any

import pytest

from vietdrugai.graph.cache import (
    InMemoryCache,
    RedisCache,
    decode_edges,
    encode_edges,
    make_pair_key,
)
from vietdrugai.graph.knowledge_graph import _INTERACTION_QUERY, KnowledgeGraph

EDGE = {
    "drug_a": "warfarin",
    "drug_b": "aspirin",
    "severity": "high",
    "mechanism": "additive bleeding risk",
    "advice": "avoid",
    "reference": "BNF",
}


# --- R3: query runs offline against a mocked async driver ----------------------
async def test_find_interactions_maps_records_to_dicts(mock_neo4j_driver: Any) -> None:
    driver, _run_mock = mock_neo4j_driver([EDGE])
    kg = KnowledgeGraph(driver=driver)
    result = await kg.find_interactions("warfarin", "aspirin")
    assert result == [EDGE]
    assert isinstance(result, list) and all(isinstance(r, dict) for r in result)


async def test_find_interactions_uses_bound_parameters(mock_neo4j_driver: Any) -> None:
    driver, run_mock = mock_neo4j_driver([EDGE])
    kg = KnowledgeGraph(driver=driver)
    await kg.find_interactions("warfarin", "aspirin")
    run_mock.assert_awaited_once()
    args, kwargs = run_mock.call_args
    query = args[0]
    # Parameterised — drug names bound as $a/$b, never interpolated into Cypher.
    assert "INTERACTS_WITH" in query
    assert "$a" in query and "$b" in query
    assert kwargs == {"a": "warfarin", "b": "aspirin"}
    assert "warfarin" not in query and "aspirin" not in query


async def test_find_interactions_empty_result_returns_empty_list(
    mock_neo4j_driver: Any,
) -> None:
    driver, _ = mock_neo4j_driver([])
    kg = KnowledgeGraph(driver=driver)
    assert await kg.find_interactions("a", "b") == []


# --- R4: bidirectional query ---------------------------------------------------
def test_query_is_undirected() -> None:
    # No directed arrowhead immediately after the relationship `]`.
    assert "]->(" not in _INTERACTION_QUERY
    assert "]-(" in _INTERACTION_QUERY


async def test_find_interactions_order_independent(mock_neo4j_driver: Any) -> None:
    driver, run_mock = mock_neo4j_driver([EDGE])
    kg = KnowledgeGraph(driver=driver)
    forward = await kg.find_interactions("warfarin", "aspirin")
    reverse = await kg.find_interactions("aspirin", "warfarin")
    assert forward == reverse == [EDGE]
    # Same undirected query both times.
    assert run_mock.call_args_list[0].args[0] == run_mock.call_args_list[1].args[0]


# --- R5: Redis cache hit/miss --------------------------------------------------
async def test_cache_miss_queries_neo4j_and_sets_ttl(
    mock_neo4j_driver: Any, fake_redis: Any
) -> None:
    driver, run_mock = mock_neo4j_driver([EDGE])
    cache = RedisCache.from_client(fake_redis)
    kg = KnowledgeGraph(driver=driver, cache=cache, cache_ttl_seconds=300)

    key = make_pair_key("warfarin", "aspirin")
    result = await kg.find_interactions("warfarin", "aspirin")

    assert result == [EDGE]
    # Miss: get consulted, returned None, Neo4j queried exactly once.
    assert fake_redis.get_calls == [key]
    run_mock.assert_awaited_once()
    # Stored with the configured TTL.
    assert len(fake_redis.set_calls) == 1
    set_key, set_val, set_ttl = fake_redis.set_calls[0]
    assert set_key == key and set_ttl == 300
    assert decode_edges(set_val) == [EDGE]


async def test_cache_hit_skips_neo4j(mock_neo4j_driver: Any, fake_redis: Any) -> None:
    driver, run_mock = mock_neo4j_driver([EDGE])
    key = make_pair_key("warfarin", "aspirin")
    fake_redis.store[key] = encode_edges([EDGE])  # pre-seed a hit
    cache = RedisCache.from_client(fake_redis)
    kg = KnowledgeGraph(driver=driver, cache=cache)

    result = await kg.find_interactions("warfarin", "aspirin")

    assert result == [EDGE]
    assert fake_redis.get_calls == [key]
    run_mock.assert_not_awaited()  # Neo4j NOT touched on a hit.
    assert fake_redis.set_calls == []


async def test_cache_hit_is_order_independent(
    mock_neo4j_driver: Any, fake_redis: Any
) -> None:
    driver, run_mock = mock_neo4j_driver([EDGE])
    # Seed under the forward order; query the reverse order -> still a hit.
    fake_redis.store[make_pair_key("warfarin", "aspirin")] = encode_edges([EDGE])
    kg = KnowledgeGraph(driver=driver, cache=RedisCache.from_client(fake_redis))
    result = await kg.find_interactions("aspirin", "warfarin")
    assert result == [EDGE]
    run_mock.assert_not_awaited()


async def test_inmemory_cache_round_trip(mock_neo4j_driver: Any) -> None:
    driver, run_mock = mock_neo4j_driver([EDGE])
    cache = InMemoryCache()
    kg = KnowledgeGraph(driver=driver, cache=cache, cache_ttl_seconds=42)
    first = await kg.find_interactions("warfarin", "aspirin")
    second = await kg.find_interactions("warfarin", "aspirin")  # served from cache
    assert first == second == [EDGE]
    run_mock.assert_awaited_once()  # only the first call hit Neo4j


# --- close + construction guards ----------------------------------------------
async def test_close_delegates_to_driver(mock_neo4j_driver: Any) -> None:
    driver, _ = mock_neo4j_driver([])
    kg = KnowledgeGraph(driver=driver)
    await kg.close()
    driver.close.assert_awaited_once()


def test_construction_requires_driver_or_credentials() -> None:
    with pytest.raises(ValueError, match="requires either a driver"):
        KnowledgeGraph()


# --- cache helpers -------------------------------------------------------------
def test_make_pair_key_normalises_and_is_order_independent() -> None:
    assert make_pair_key("Warfarin", " aspirin ") == make_pair_key("ASPIRIN", "warfarin")


def test_encode_decode_round_trip() -> None:
    assert decode_edges(encode_edges([EDGE])) == [EDGE]
    assert decode_edges(encode_edges([EDGE]).encode("utf-8")) == [EDGE]
