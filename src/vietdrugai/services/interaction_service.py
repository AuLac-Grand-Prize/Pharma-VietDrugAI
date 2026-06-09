"""Business logic — orchestrate graph lookup + personalised risk scoring."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from vietdrugai.graph.knowledge_graph import KnowledgeGraph
from vietdrugai.models.personalization import DeterministicPersonalizer, Personalizer


@dataclass(frozen=True)
class InteractionResult:
    risk_level: str
    interactions: list[dict[str, Any]]
    personalized_score: float
    latency_ms: int


class InteractionService:
    """Check a new medication against current meds and personalise the risk.

    The knowledge graph supplies the interaction edges; the injected
    :class:`~vietdrugai.models.personalization.Personalizer` turns those edges
    plus the patient context into a ``personalized_score`` in ``[0.0, 1.0]``.
    With no personalizer supplied, a deterministic adapter is used, so the score
    still varies with ``patient_context`` without requiring a GNN checkpoint.
    """

    def __init__(
        self,
        kg: KnowledgeGraph,
        review_threshold: float = 0.85,
        personalizer: Personalizer | None = None,
    ) -> None:
        self._kg = kg
        self._review_threshold = review_threshold
        self._personalizer: Personalizer = personalizer or DeterministicPersonalizer()

    async def check(
        self,
        current_meds: list[str],
        new_med: str,
        patient_context: dict[str, Any],
    ) -> InteractionResult:
        start = perf_counter()
        all_pairs: list[dict[str, Any]] = []
        for med in current_meds:
            edges = await self._kg.find_interactions(med, new_med)
            all_pairs.extend(edges)
        # Personalised score is a real function of patient_context (age, weight,
        # eGFR, conditions) via the GNN when a checkpoint exists, else the
        # deterministic adapter. Empty edges => 0.0.
        score = self._personalizer.score(all_pairs, patient_context)
        risk = self._classify_risk(all_pairs)
        elapsed_ms = int((perf_counter() - start) * 1000)
        return InteractionResult(
            risk_level=risk,
            interactions=all_pairs,
            personalized_score=score,
            latency_ms=elapsed_ms,
        )

    @staticmethod
    def _classify_risk(pairs: list[dict[str, Any]]) -> str:
        if not pairs:
            return "none"
        # Normalise severity casing/whitespace and coerce missing/None to "low"
        # BEFORE the precedence check. A graph storing "HIGH"/"Contraindicated"
        # (any non-lowercase form) must NOT silently downgrade to "low" — that
        # would be a missed high-severity interaction (P0 safety false-negative).
        severities = {str(p.get("severity") or "low").strip().lower() for p in pairs}
        if "contraindicated" in severities or "high" in severities:
            return "high"
        if "moderate" in severities:
            return "moderate"
        return "low"

    def needs_human_review(self, score: float) -> bool:
        return score < self._review_threshold
