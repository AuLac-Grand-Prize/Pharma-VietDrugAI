from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter()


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


@router.post("/check-interactions", response_model=CheckInteractionsResponse)
async def check_interactions(req: CheckInteractionsRequest) -> CheckInteractionsResponse:
    # TODO: wire up InteractionService (graph query + GNN inference)
    return CheckInteractionsResponse(
        risk_level="none",
        interactions=[],
        personalized_score=0.0,
        human_review_required=False,
        latency_ms=0,
    )
