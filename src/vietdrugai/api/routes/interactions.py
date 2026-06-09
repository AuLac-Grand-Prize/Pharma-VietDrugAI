"""`POST /v1/check-interactions` — wired to :class:`InteractionService`.

The route depends on ``get_interaction_service`` (a FastAPI dependency), maps
the service's :class:`~vietdrugai.services.interaction_service.InteractionResult`
onto the public :class:`CheckInteractionsResponse`, and reports a measured
``latency_ms``. Tests override the dependency with a fake service (mocked KG +
deterministic score) so no live Neo4j/Redis/GNN is needed.

The public DTO contract is fixed: field names/shapes are unchanged and
``personalized_score`` stays constrained to ``[0.0, 1.0]``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from vietdrugai.core.config import Settings, get_settings
from vietdrugai.graph.cache import InMemoryCache, InteractionCache, RedisCache
from vietdrugai.graph.knowledge_graph import KnowledgeGraph
from vietdrugai.models.personalization import build_personalizer
from vietdrugai.services.interaction_service import InteractionService

router = APIRouter()


def _build_cache(redis_url: str) -> InteractionCache:
    """Use real Redis when the package is installed; else an in-process cache.

    ``RedisCache`` imports ``redis`` lazily on construction, so environments
    without the optional dependency (dev/CI) degrade to ``InMemoryCache`` instead
    of failing at startup. No network call is made here — the client connects
    lazily on first use.
    """
    try:
        return RedisCache(redis_url)
    except ImportError:
        return InMemoryCache()


class PatientContext(BaseModel):
    age: int = Field(ge=0, le=120)
    weight_kg: float | None = Field(default=None, ge=0)
    egfr: float | None = Field(default=None, description="Estimated GFR (mL/min/1.73m²)")
    conditions: list[str] = Field(default_factory=list)


class CheckInteractionsRequest(BaseModel):
    patient_id: str
    current_medications: list[str]
    new_medication: str
    patient_context: PatientContext


class Interaction(BaseModel):
    drug_a: str
    drug_b: str
    severity: Literal["low", "moderate", "high", "contraindicated"]
    mechanism: str
    clinical_advice: str
    reference: str


class CheckInteractionsResponse(BaseModel):
    risk_level: Literal["none", "low", "moderate", "high"]
    interactions: list[Interaction]
    personalized_score: float = Field(ge=0.0, le=1.0)
    human_review_required: bool
    latency_ms: int


@lru_cache
def _build_service() -> InteractionService:  # pragma: no cover - needs live Neo4j/Redis
    """Construct the production service from settings (cached per process).

    Heavy resources stay lazy: the Neo4j driver is created lazily inside
    :class:`KnowledgeGraph`, the GNN is only loaded by
    :func:`build_personalizer` when a checkpoint exists, and Redis is created
    lazily by the cache layer.
    """
    settings: Settings = get_settings()
    kg = KnowledgeGraph(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        cache=_build_cache(settings.redis_url),
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )
    personalizer = build_personalizer(
        settings.model_checkpoint,
        embedding_dim=settings.embedding_dim,
        device=settings.device,
    )
    return InteractionService(
        kg,
        review_threshold=settings.human_review_confidence_threshold,
        personalizer=personalizer,
    )


def get_interaction_service() -> InteractionService:  # pragma: no cover - overridden in tests
    """FastAPI dependency — overridden in tests with a fake service."""
    return _build_service()


_VALID_SEVERITIES = frozenset({"low", "moderate", "high", "contraindicated"})


def _coerce_severity(raw: object) -> Literal["low", "moderate", "high", "contraindicated"]:
    """Coerce a raw KG severity to a valid ``Interaction.severity`` literal.

    A Neo4j edge may carry the ``severity`` key with value ``None`` (or any
    non-lowercase/whitespace-padded string), which would otherwise fail the
    ``Literal[...]`` DTO and surface as an HTTP 500. Normalise casing/whitespace
    and fall back to ``"low"`` for missing/None/unrecognised values.
    """
    value = str(raw or "low").strip().lower()
    if value not in _VALID_SEVERITIES:
        return "low"
    return value  # type: ignore[return-value]


def _map_interaction(edge: dict[str, object]) -> Interaction:
    """Map a raw KG edge dict onto the public ``Interaction`` DTO."""
    return Interaction(
        drug_a=str(edge.get("drug_a", "")),
        drug_b=str(edge.get("drug_b", "")),
        severity=_coerce_severity(edge.get("severity")),
        mechanism=str(edge.get("mechanism", "")),
        clinical_advice=str(edge.get("advice", edge.get("clinical_advice", ""))),
        reference=str(edge.get("reference", "")),
    )


@router.post("/check-interactions", response_model=CheckInteractionsResponse)
async def check_interactions(
    req: CheckInteractionsRequest,
    service: Annotated[InteractionService, Depends(get_interaction_service)],
) -> CheckInteractionsResponse:
    result = await service.check(
        current_meds=req.current_medications,
        new_med=req.new_medication,
        patient_context=req.patient_context.model_dump(),
    )
    return CheckInteractionsResponse(
        risk_level=result.risk_level,
        interactions=[_map_interaction(edge) for edge in result.interactions],
        personalized_score=result.personalized_score,
        human_review_required=service.needs_human_review(result.personalized_score),
        latency_ms=result.latency_ms,
    )
