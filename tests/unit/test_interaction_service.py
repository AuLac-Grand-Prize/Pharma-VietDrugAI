"""Unit tests for InteractionService: risk matrix, review boundary, scoring."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from vietdrugai.services.interaction_service import InteractionResult, InteractionService


def _sev(*labels: str) -> list[dict[str, Any]]:
    return [{"severity": s} for s in labels]


# --- R1: risk-classification matrix -------------------------------------------
@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        ([], "none"),
        (_sev("low"), "low"),
        (_sev("moderate"), "moderate"),
        (_sev("high"), "high"),
        (_sev("contraindicated"), "high"),
        (_sev("low", "low"), "low"),
        (_sev("low", "moderate"), "moderate"),
        (_sev("moderate", "low"), "moderate"),
        (_sev("high", "moderate"), "high"),
        (_sev("high", "low"), "high"),
        (_sev("moderate", "high", "low"), "high"),
        (_sev("contraindicated", "moderate"), "high"),
        (_sev("contraindicated", "high"), "high"),
    ],
)
def test_classify_risk_matrix(pairs: list[dict[str, Any]], expected: str) -> None:
    assert InteractionService._classify_risk(pairs) == expected


def test_classify_risk_high_precedence_over_moderate_and_low() -> None:
    assert InteractionService._classify_risk(_sev("low", "moderate", "high")) == "high"


def test_classify_risk_defaults_missing_severity_to_low() -> None:
    assert InteractionService._classify_risk([{}]) == "low"


# --- Severity casing must NOT downgrade a high-severity interaction (P0 safety) -
@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        (_sev("HIGH"), "high"),
        (_sev("High"), "high"),
        (_sev("Contraindicated"), "high"),
        (_sev("CONTRAINDICATED"), "high"),
        (_sev("Moderate"), "moderate"),
        (_sev("MODERATE"), "moderate"),
        (_sev("LOW"), "low"),
        (_sev(" High "), "high"),  # whitespace-padded
        (_sev("low", "HIGH"), "high"),  # mixed case in a set, high must win
        (_sev("LOW", "Moderate"), "moderate"),
    ],
)
def test_classify_risk_is_case_insensitive(
    pairs: list[dict[str, Any]], expected: str
) -> None:
    assert InteractionService._classify_risk(pairs) == expected


def test_classify_risk_uppercase_high_not_downgraded() -> None:
    # Regression: a graph storing "HIGH" must not silently become risk_level="low".
    assert InteractionService._classify_risk([{"severity": "HIGH"}]) == "high"


def test_classify_risk_mixedcase_contraindicated_not_downgraded() -> None:
    assert InteractionService._classify_risk([{"severity": "Contraindicated"}]) == "high"


def test_classify_risk_none_severity_coerced_to_low() -> None:
    # A present-but-None severity must coerce to "low", not raise.
    assert InteractionService._classify_risk([{"severity": None}]) == "low"


# --- R2: needs_human_review boundary ------------------------------------------
def _service() -> InteractionService:
    return InteractionService(kg=AsyncMock())


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.84, True), (0.85, False), (0.86, False), (0.0, True), (1.0, False)],
)
def test_needs_human_review_default_threshold(score: float, expected: bool) -> None:
    assert _service().needs_human_review(score) is expected


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.69, True), (0.70, False), (0.71, False)],
)
def test_needs_human_review_custom_threshold(score: float, expected: bool) -> None:
    svc = InteractionService(kg=AsyncMock(), review_threshold=0.70)
    assert svc.needs_human_review(score) is expected


# --- R6: personalized_score varies with patient_context -----------------------
def _kg_returning(edges: list[dict[str, Any]]) -> AsyncMock:
    kg = AsyncMock()
    kg.find_interactions = AsyncMock(return_value=list(edges))
    return kg


@pytest.fixture
def renal_high_edge() -> list[dict[str, Any]]:
    return [
        {
            "drug_a": "gentamicin",
            "drug_b": "furosemide",
            "severity": "high",
            "mechanism": "additive nephrotoxicity; reduced renal clearance",
            "advice": "monitor eGFR and drug levels",
            "reference": "BNF",
        }
    ]


async def test_score_varies_with_patient_context(renal_high_edge: list[dict[str, Any]]) -> None:
    svc = InteractionService(kg=_kg_returning(renal_high_edge))
    young = await svc.check(["gentamicin"], "furosemide", {"age": 30, "egfr": 95})
    old = await svc.check(["gentamicin"], "furosemide", {"age": 85, "egfr": 25})
    assert young.personalized_score != old.personalized_score
    assert 0.0 <= young.personalized_score <= 1.0
    assert 0.0 <= old.personalized_score <= 1.0


async def test_empty_interactions_score_zero() -> None:
    svc = InteractionService(kg=_kg_returning([]))
    res = await svc.check(["aspirin"], "paracetamol", {"age": 40})
    assert isinstance(res, InteractionResult)
    assert res.personalized_score == 0.0
    assert res.risk_level == "none"
    assert res.interactions == []


async def test_check_aggregates_edges_across_current_meds(
    renal_high_edge: list[dict[str, Any]],
) -> None:
    kg = AsyncMock()
    kg.find_interactions = AsyncMock(return_value=list(renal_high_edge))
    svc = InteractionService(kg=kg)
    res = await svc.check(["a", "b", "c"], "newdrug", {"age": 50, "egfr": 80})
    assert kg.find_interactions.await_count == 3
    assert len(res.interactions) == 3
    assert res.risk_level == "high"


# --- R7: eGFR monotonicity (renal) --------------------------------------------
async def test_renal_egfr_monotonicity(renal_high_edge: list[dict[str, Any]]) -> None:
    svc = InteractionService(kg=_kg_returning(renal_high_edge))
    low = await svc.check(["gentamicin"], "furosemide", {"age": 60, "egfr": 20})
    high = await svc.check(["gentamicin"], "furosemide", {"age": 60, "egfr": 100})
    # Worse renal function must not reduce risk for a renally-cleared pair.
    assert low.personalized_score >= high.personalized_score
    # Non-trivial: strictly greater for this renal fixture pair.
    assert low.personalized_score > high.personalized_score


def test_service_uses_injected_personalizer() -> None:
    class _Fixed:
        def score(self, edges: list[dict[str, Any]], ctx: dict[str, Any]) -> float:
            return 0.42

    svc = InteractionService(kg=AsyncMock(), personalizer=_Fixed())
    assert svc._personalizer.score([], {}) == 0.42
