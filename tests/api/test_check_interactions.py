"""API contract tests for POST /v1/check-interactions (service dependency overridden)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_mock_neo4j_driver
from vietdrugai.api.main import app
from vietdrugai.api.routes.interactions import get_interaction_service
from vietdrugai.graph.knowledge_graph import KnowledgeGraph
from vietdrugai.services.interaction_service import InteractionService

HIGH_EDGE = {
    "drug_a": "warfarin",
    "drug_b": "aspirin",
    "severity": "high",
    "mechanism": "additive bleeding risk",
    "advice": "avoid combination",
    "reference": "BNF",
}


def _service_with_edges(edges: list[dict[str, Any]]) -> InteractionService:
    driver, _ = make_mock_neo4j_driver(edges)
    return InteractionService(KnowledgeGraph(driver=driver))


def _client_with_service(service: InteractionService) -> Iterator[TestClient]:
    app.dependency_overrides[get_interaction_service] = lambda: service
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_interaction_service, None)


@pytest.fixture
def high_client() -> Iterator[TestClient]:
    yield from _client_with_service(_service_with_edges([HIGH_EDGE]))


@pytest.fixture
def empty_client() -> Iterator[TestClient]:
    yield from _client_with_service(_service_with_edges([]))


def _valid_body(**overrides: Any) -> dict[str, Any]:
    body = {
        "patient_id": "p-123",
        "current_medications": ["warfarin"],
        "new_medication": "aspirin",
        "patient_context": {"age": 72, "egfr": 40, "conditions": ["atrial fibrillation"]},
    }
    body.update(overrides)
    return body


# --- R9: happy path ------------------------------------------------------------
def test_high_severity_pair_returns_200_and_high_risk(high_client: TestClient) -> None:
    resp = high_client.post("/v1/check-interactions", json=_valid_body())
    assert resp.status_code == 200
    data = resp.json()
    assert data["risk_level"] == "high"
    assert len(data["interactions"]) == 1
    interaction = data["interactions"][0]
    assert interaction["severity"] == "high"
    assert interaction["drug_a"] == "warfarin" and interaction["drug_b"] == "aspirin"
    assert interaction["clinical_advice"] == "avoid combination"
    assert 0.0 <= data["personalized_score"] <= 1.0
    assert data["personalized_score"] > 0.0
    assert isinstance(data["human_review_required"], bool)
    assert isinstance(data["latency_ms"], int)


def test_response_validates_against_schema(high_client: TestClient) -> None:
    from vietdrugai.api.routes.interactions import CheckInteractionsResponse

    resp = high_client.post("/v1/check-interactions", json=_valid_body())
    # Round-trips through the public response model without error.
    model = CheckInteractionsResponse.model_validate(resp.json())
    assert model.risk_level == "high"


def test_human_review_required_when_score_below_threshold(high_client: TestClient) -> None:
    # Default threshold 0.85; a single high edge for a younger renal-normal patient
    # scores below 0.85 -> review required.
    body = _valid_body(patient_context={"age": 30, "egfr": 95, "conditions": []})
    data = high_client.post("/v1/check-interactions", json=body).json()
    assert data["personalized_score"] < 0.85
    assert data["human_review_required"] is True


# --- R10: validation & error paths --------------------------------------------
def test_age_out_of_range_returns_422(empty_client: TestClient) -> None:
    resp = empty_client.post(
        "/v1/check-interactions", json=_valid_body(patient_context={"age": 200})
    )
    assert resp.status_code == 422


def test_negative_age_returns_422(empty_client: TestClient) -> None:
    resp = empty_client.post(
        "/v1/check-interactions", json=_valid_body(patient_context={"age": -1})
    )
    assert resp.status_code == 422


def test_missing_new_medication_returns_422(empty_client: TestClient) -> None:
    body = _valid_body()
    del body["new_medication"]
    assert empty_client.post("/v1/check-interactions", json=body).status_code == 422


def test_missing_patient_context_returns_422(empty_client: TestClient) -> None:
    body = _valid_body()
    del body["patient_context"]
    assert empty_client.post("/v1/check-interactions", json=body).status_code == 422


def test_negative_egfr_returns_422_via_weight(empty_client: TestClient) -> None:
    resp = empty_client.post(
        "/v1/check-interactions",
        json=_valid_body(patient_context={"age": 50, "weight_kg": -5}),
    )
    assert resp.status_code == 422


def test_no_interaction_returns_200_none_and_empty(empty_client: TestClient) -> None:
    resp = empty_client.post(
        "/v1/check-interactions",
        json=_valid_body(new_medication="paracetamol"),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["risk_level"] == "none"
    assert data["interactions"] == []
    assert data["personalized_score"] == 0.0


def test_no_500_on_valid_and_invalid(high_client: TestClient) -> None:
    ok = high_client.post("/v1/check-interactions", json=_valid_body())
    bad = high_client.post("/v1/check-interactions", json={"patient_id": "x"})
    assert ok.status_code == 200
    assert bad.status_code == 422
    assert ok.status_code < 500 and bad.status_code < 500


# --- Null / missing severity from the graph must not 500 ----------------------
NULL_SEVERITY_EDGE = {
    "drug_a": "warfarin",
    "drug_b": "aspirin",
    "severity": None,  # key present, value None (real Neo4j shape)
    "mechanism": "additive bleeding risk",
    "advice": "monitor closely",
    "reference": "BNF",
}

MISSING_SEVERITY_EDGE = {
    "drug_a": "warfarin",
    "drug_b": "aspirin",
    # no "severity" key at all
    "mechanism": "additive bleeding risk",
    "advice": "monitor closely",
    "reference": "BNF",
}

UPPERCASE_SEVERITY_EDGE = {**HIGH_EDGE, "severity": "HIGH"}


@pytest.fixture
def null_severity_client() -> Iterator[TestClient]:
    yield from _client_with_service(_service_with_edges([NULL_SEVERITY_EDGE]))


@pytest.fixture
def missing_severity_client() -> Iterator[TestClient]:
    yield from _client_with_service(_service_with_edges([MISSING_SEVERITY_EDGE]))


@pytest.fixture
def uppercase_severity_client() -> Iterator[TestClient]:
    yield from _client_with_service(_service_with_edges([UPPERCASE_SEVERITY_EDGE]))


_VALID_RISK_LEVELS = {"none", "low", "moderate", "high"}
_VALID_SEVERITIES = {"low", "moderate", "high", "contraindicated"}


def test_null_severity_edge_returns_200_not_500(null_severity_client: TestClient) -> None:
    # Regression: a Neo4j edge with severity=None previously failed the
    # Literal[...] DTO -> HTTP 500. It must now return 200 with a valid literal.
    resp = null_severity_client.post("/v1/check-interactions", json=_valid_body())
    assert resp.status_code == 200
    data = resp.json()
    assert data["risk_level"] in _VALID_RISK_LEVELS
    assert len(data["interactions"]) == 1
    assert data["interactions"][0]["severity"] in _VALID_SEVERITIES
    # None severity is coerced to "low" and so classified "low" risk.
    assert data["interactions"][0]["severity"] == "low"
    assert data["risk_level"] == "low"


def test_missing_severity_edge_returns_200_not_500(missing_severity_client: TestClient) -> None:
    resp = missing_severity_client.post("/v1/check-interactions", json=_valid_body())
    assert resp.status_code == 200
    data = resp.json()
    assert data["risk_level"] in _VALID_RISK_LEVELS
    assert data["interactions"][0]["severity"] in _VALID_SEVERITIES


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "low"),
        ("", "low"),
        ("  ", "low"),
        ("low", "low"),
        ("HIGH", "high"),
        ("High", "high"),
        ("Contraindicated", "contraindicated"),
        (" Moderate ", "moderate"),
        ("banana", "low"),  # unrecognised string -> safe default, never raises
    ],
)
def test_coerce_severity_normalises_and_defaults(raw: object, expected: str) -> None:
    from vietdrugai.api.routes.interactions import _coerce_severity

    assert _coerce_severity(raw) == expected


def test_uppercase_severity_edge_yields_high_risk(uppercase_severity_client: TestClient) -> None:
    # End-to-end: an edge stored as "HIGH" must surface risk_level "high",
    # not be silently downgraded.
    resp = uppercase_severity_client.post("/v1/check-interactions", json=_valid_body())
    assert resp.status_code == 200
    data = resp.json()
    assert data["risk_level"] == "high"
    assert data["interactions"][0]["severity"] == "high"


def test_health_endpoint_ok(empty_client: TestClient) -> None:
    resp = empty_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# --- production cache wiring (offline-safe fallback) ---------------------------
def test_build_cache_falls_back_to_inmemory_without_redis() -> None:
    """Without the optional `redis` package, the factory degrades gracefully."""
    from vietdrugai.api.routes.interactions import _build_cache
    from vietdrugai.graph.cache import InMemoryCache, InteractionCache

    cache = _build_cache("redis://localhost:6379/0")
    assert isinstance(cache, InteractionCache)
    # In the offline suite redis is not installed -> in-memory fallback.
    assert isinstance(cache, InMemoryCache)
