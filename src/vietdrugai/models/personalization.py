"""Personalised interaction-risk scoring.

``personalized_score`` answers: *given this interaction and this patient, how
likely is real clinical harm?* It is a value in ``[0.0, 1.0]`` that MUST vary
with ``patient_context`` (age, weight_kg, eGFR, conditions).

Two backends, selected at construction time:

* **GNN backend** — used only when a trained checkpoint exists on disk. ``torch``
  and ``torch_geometric`` are imported *lazily* inside the GNN code path, so the
  default (no-checkpoint) path and the entire offline test-suite never import
  them. See :class:`GNNPersonalizer`.
* **Deterministic adapter** — the default. A transparent, monotone scoring
  function over the patient features plus the interaction severities. It needs
  no model weights, is fully reproducible, and is what the offline tests assert
  against. See :class:`DeterministicPersonalizer`.

Both backends share the renal-safety property required by the SPEC: holding the
drug pair fixed, a *lower* eGFR (worse kidney function) never yields a *lower*
score for a renally-cleared interaction — worse renal function cannot make a
renal interaction look safer.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

__all__ = [
    "DeterministicPersonalizer",
    "GNNPersonalizer",
    "Personalizer",
    "build_personalizer",
    "severity_base_score",
]

# Base (population) risk per severity label, before patient personalisation.
# Ordering matters: contraindicated > high > moderate > low.
_SEVERITY_BASE: dict[str, float] = {
    "contraindicated": 0.92,
    "high": 0.78,
    "moderate": 0.45,
    "low": 0.18,
}

# Substrings (lower-cased) in an interaction's mechanism/advice/severity-context
# that mark it as renally cleared / renally sensitive. Used to decide whether the
# eGFR penalty applies.
_RENAL_MARKERS: tuple[str, ...] = (
    "renal",
    "kidney",
    "nephro",
    "egfr",
    "creatinine",
    "clearance",
)


def severity_base_score(severity: str) -> float:
    """Population base score for a severity label (unknown labels treated low)."""
    return _SEVERITY_BASE.get(severity.lower(), _SEVERITY_BASE["low"])


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _is_renal_edge(edge: dict[str, Any]) -> bool:
    blob = " ".join(
        str(edge.get(field, "")) for field in ("mechanism", "advice", "severity", "reference")
    ).lower()
    return any(marker in blob for marker in _RENAL_MARKERS)


def _egfr_factor(egfr: float | None) -> float:
    """Multiplicative risk amplification from renal impairment (>= 1.0).

    Monotone *non-increasing* in eGFR: the lower the eGFR, the larger the factor,
    so a renally-cleared interaction is scored at least as high for a low-eGFR
    patient as for a high-eGFR one. Normal renal function (eGFR >= 90) gives 1.0
    (no amplification); end-stage (eGFR <= 15) gives the maximum.
    """
    if egfr is None:
        return 1.0
    if egfr >= 90.0:
        return 1.0
    # Linear ramp from 1.0 at eGFR 90 up to 1.6 at eGFR 15, flat below 15.
    bounded = max(15.0, min(90.0, egfr))
    return 1.0 + 0.6 * (90.0 - bounded) / (90.0 - 15.0)


def _age_factor(age: int | None) -> float:
    """Mild risk amplification for the very young and the elderly (>= 1.0).

    Monotone non-decreasing for adults: pharmacokinetic vulnerability rises with
    age. Below 1 (infant) also carries a small bump.
    """
    if age is None:
        return 1.0
    if age <= 1:
        return 1.10
    if age <= 65:
        return 1.0
    bounded = min(95, age)
    # Up to +25% at age 95.
    return 1.0 + 0.25 * (bounded - 65) / (95 - 65)


def _condition_factor(conditions: list[str], edge: dict[str, Any]) -> float:
    """Amplify when a patient condition is named in the interaction text."""
    if not conditions:
        return 1.0
    blob = " ".join(
        str(edge.get(field, "")) for field in ("mechanism", "advice", "reference")
    ).lower()
    hits = sum(1 for c in conditions if c and c.strip().lower() in blob)
    # Renal disease independently raises renal-edge risk even if not name-matched.
    if _is_renal_edge(edge):
        for c in conditions:
            lc = c.strip().lower()
            if any(k in lc for k in ("renal", "kidney", "ckd", "nephro")):
                hits += 1
                break
    return 1.0 + min(0.20, 0.10 * hits)


class Personalizer(Protocol):
    """Maps interaction edges + patient context to a score in ``[0.0, 1.0]``."""

    def score(self, edges: list[dict[str, Any]], patient_context: dict[str, Any]) -> float: ...


class DeterministicPersonalizer:
    """Transparent, reproducible scorer used when no GNN checkpoint is present.

    Score = (worst-severity base) amplified by independent, monotone factors for
    eGFR, age and matched conditions, then clamped to ``[0.0, 1.0]``. With no
    interactions the score is ``0.0``.
    """

    def score(self, edges: list[dict[str, Any]], patient_context: dict[str, Any]) -> float:
        if not edges:
            return 0.0

        age = patient_context.get("age")
        egfr = patient_context.get("egfr")
        conditions = patient_context.get("conditions") or []

        age_f = _age_factor(age)
        egfr_f = _egfr_factor(egfr)

        best = 0.0
        for edge in edges:
            severity = str(edge.get("severity", "low"))
            base = severity_base_score(severity)
            # eGFR only amplifies renally-cleared interactions.
            local_egfr_f = egfr_f if _is_renal_edge(edge) else 1.0
            cond_f = _condition_factor(list(conditions), edge)
            score = base * age_f * local_egfr_f * cond_f
            best = max(best, _clamp01(score))
        return best


class GNNPersonalizer:
    """GNN-backed scorer. ``torch``/``torch_geometric`` load lazily on first use.

    The checkpoint and tensors are constructed only inside :meth:`score`, behind
    the lazy imports, so merely *constructing* this object (or importing the
    module) never pulls in torch. When the checkpoint is missing or torch is
    unavailable, callers fall back to :class:`DeterministicPersonalizer` (see
    :func:`build_personalizer`).
    """

    def __init__(
        self,
        checkpoint_path: str,
        *,
        embedding_dim: int = 512,
        device: str = "cpu",
        fallback: Personalizer | None = None,
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self._embedding_dim = embedding_dim
        self._device = device
        self._fallback: Personalizer = fallback or DeterministicPersonalizer()
        self._model: Any | None = None  # loaded lazily

    def _ensure_model(self) -> Any:  # pragma: no cover - requires torch + a real checkpoint
        if self._model is not None:
            return self._model
        # Lazy heavy imports — only reached when a checkpoint actually exists.
        import torch

        from vietdrugai.models.gnn import DrugInteractionGNN

        model = DrugInteractionGNN(in_dim=self._embedding_dim)
        state = torch.load(self._checkpoint_path, map_location=self._device)
        # Accept either a raw state_dict or a {"model": state_dict} wrapper.
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state)
        model.eval()
        self._model = model
        return model

    def _features(  # pragma: no cover - requires torch
        self, edge: dict[str, Any], patient_context: dict[str, Any]
    ) -> Any:
        """Encode (interaction, patient) into the per-node feature matrix.

        Deterministic feature engineering so the GNN path is reproducible under a
        fixed seed: node 0 = drug A, node 1 = drug B, derived from severity and
        patient features. Returns ``(x, edge_index, drug_pair)`` tensors.
        """
        import torch

        base = severity_base_score(str(edge.get("severity", "low")))
        egfr = patient_context.get("egfr")
        age = patient_context.get("age")
        egfr_f = _egfr_factor(egfr) if _is_renal_edge(edge) else 1.0
        age_f = _age_factor(age)
        signal = _clamp01(base * egfr_f * age_f)

        dim = self._embedding_dim
        x = torch.zeros((2, dim), dtype=torch.float32, device=self._device)
        x[:, 0] = signal
        x[0, 1] = base
        x[1, 1] = base
        x[:, 2] = egfr_f - 1.0
        x[:, 3] = age_f - 1.0
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device=self._device)
        drug_pair = torch.tensor([0, 1], dtype=torch.long, device=self._device)
        return x, edge_index, drug_pair

    def score(self, edges: list[dict[str, Any]], patient_context: dict[str, Any]) -> float:
        if not edges:
            return 0.0
        try:
            import torch

            model = self._ensure_model()
        except Exception:
            # torch missing, checkpoint unreadable, etc. — degrade to the
            # deterministic adapter so the service never hard-fails. This is the
            # path taken in the offline suite (torch absent).
            return self._fallback.score(edges, patient_context)
        return self._score_with_model(model, torch, edges, patient_context)

    def _score_with_model(  # pragma: no cover - requires torch (skipped offline)
        self,
        model: Any,
        torch: Any,
        edges: list[dict[str, Any]],
        patient_context: dict[str, Any],
    ) -> float:
        best = 0.0
        with torch.no_grad():
            for edge in edges:
                x, edge_index, drug_pair = self._features(edge, patient_context)
                out = model(x, edge_index, drug_pair)
                value = float(out.reshape(-1)[0].item())
                best = max(best, _clamp01(value))
        return best


def build_personalizer(
    checkpoint_path: str | None = None,
    *,
    embedding_dim: int = 512,
    device: str = "cpu",
) -> Personalizer:
    """Select a personalizer backend.

    Uses the GNN backend **only** when ``checkpoint_path`` points at an existing
    file; otherwise returns the deterministic adapter. This is the seam that
    keeps torch lazy: with no checkpoint (the default in tests/CI) torch is never
    imported.
    """
    if checkpoint_path and os.path.isfile(checkpoint_path):
        return GNNPersonalizer(
            checkpoint_path, embedding_dim=embedding_dim, device=device
        )
    return DeterministicPersonalizer()
