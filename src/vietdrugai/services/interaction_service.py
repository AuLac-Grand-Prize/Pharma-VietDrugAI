"""Business logic — orchestrate graph lookup + GNN personalization scoring."""

from dataclasses import dataclass
from time import perf_counter

from vietdrugai.graph.knowledge_graph import KnowledgeGraph


@dataclass(frozen=True)
class InteractionResult:
    risk_level: str
    interactions: list[dict]
    personalized_score: float
    latency_ms: int


class InteractionService:
    def __init__(self, kg: KnowledgeGraph, review_threshold: float = 0.85) -> None:
        self._kg = kg
        self._review_threshold = review_threshold

    async def check(
        self,
        current_meds: list[str],
        new_med: str,
        patient_context: dict,
    ) -> InteractionResult:
        start = perf_counter()
        all_pairs: list[dict] = []
        for med in current_meds:
            edges = await self._kg.find_interactions(med, new_med)
            all_pairs.extend(edges)
        # TODO: GNN-based personalization scoring with patient_context
        score = 0.0
        risk = self._classify_risk(all_pairs)
        elapsed_ms = int((perf_counter() - start) * 1000)
        return InteractionResult(
            risk_level=risk,
            interactions=all_pairs,
            personalized_score=score,
            latency_ms=elapsed_ms,
        )

    @staticmethod
    def _classify_risk(pairs: list[dict]) -> str:
        if not pairs:
            return "none"
        severities = {p.get("severity", "low") for p in pairs}
        if "contraindicated" in severities or "high" in severities:
            return "high"
        if "moderate" in severities:
            return "moderate"
        return "low"

    def needs_human_review(self, score: float) -> bool:
        return score < self._review_threshold
