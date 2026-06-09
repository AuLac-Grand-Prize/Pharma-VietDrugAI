"""Tests for the personalization adapter (and GNN backend selection)."""

from __future__ import annotations

from typing import Any

import pytest

from vietdrugai.models.personalization import (
    DeterministicPersonalizer,
    GNNPersonalizer,
    build_personalizer,
    severity_base_score,
)

RENAL_HIGH = [
    {
        "severity": "high",
        "mechanism": "reduced renal clearance; additive nephrotoxicity",
        "advice": "monitor eGFR and creatinine",
        "reference": "BNF",
    }
]
NON_RENAL_HIGH = [
    {
        "severity": "high",
        "mechanism": "CYP3A4 inhibition",
        "advice": "avoid",
        "reference": "BNF",
    }
]


@pytest.fixture
def scorer() -> DeterministicPersonalizer:
    return DeterministicPersonalizer()


def test_severity_base_ordering() -> None:
    assert (
        severity_base_score("contraindicated")
        > severity_base_score("high")
        > severity_base_score("moderate")
        > severity_base_score("low")
    )
    assert severity_base_score("unknown-label") == severity_base_score("low")


def test_empty_edges_score_zero(scorer: DeterministicPersonalizer) -> None:
    assert scorer.score([], {"age": 80, "egfr": 20}) == 0.0


def test_score_bounds_all_severities(scorer: DeterministicPersonalizer) -> None:
    ctx = {"age": 85, "egfr": 15, "conditions": ["renal disease"]}
    for sev in ("low", "moderate", "high", "contraindicated"):
        edge = [{"severity": sev, "mechanism": "renal clearance", "advice": "", "reference": ""}]
        s = scorer.score(edge, ctx)
        assert 0.0 <= s <= 1.0


def test_egfr_monotonic_for_renal_edge(scorer: DeterministicPersonalizer) -> None:
    low = scorer.score(RENAL_HIGH, {"age": 50, "egfr": 20})
    high = scorer.score(RENAL_HIGH, {"age": 50, "egfr": 100})
    assert low >= high
    assert low > high  # non-trivial


def test_egfr_does_not_amplify_non_renal_edge(scorer: DeterministicPersonalizer) -> None:
    low = scorer.score(NON_RENAL_HIGH, {"age": 50, "egfr": 20})
    high = scorer.score(NON_RENAL_HIGH, {"age": 50, "egfr": 100})
    # eGFR is irrelevant to a non-renal interaction -> identical score.
    assert low == high


def test_age_increases_risk(scorer: DeterministicPersonalizer) -> None:
    young = scorer.score(NON_RENAL_HIGH, {"age": 40})
    old = scorer.score(NON_RENAL_HIGH, {"age": 90})
    assert old >= young
    assert old > young


def test_missing_features_are_neutral(scorer: DeterministicPersonalizer) -> None:
    # No age/egfr/conditions -> factors collapse to 1.0, score == base.
    s = scorer.score(NON_RENAL_HIGH, {})
    assert s == pytest.approx(severity_base_score("high"))


def test_condition_match_amplifies(scorer: DeterministicPersonalizer) -> None:
    base = scorer.score(NON_RENAL_HIGH, {"age": 40})
    with_cond = scorer.score(NON_RENAL_HIGH, {"age": 40, "conditions": ["CYP3A4"]})
    assert with_cond > base


def test_age_none_is_neutral(scorer: DeterministicPersonalizer) -> None:
    explicit_none = scorer.score(NON_RENAL_HIGH, {"age": None})
    missing = scorer.score(NON_RENAL_HIGH, {})
    assert explicit_none == missing == pytest.approx(severity_base_score("high"))


def test_infant_age_amplifies(scorer: DeterministicPersonalizer) -> None:
    infant = scorer.score(NON_RENAL_HIGH, {"age": 1})
    adult = scorer.score(NON_RENAL_HIGH, {"age": 40})
    assert infant > adult  # +10% infant bump


def test_renal_disease_condition_amplifies_renal_edge(
    scorer: DeterministicPersonalizer,
) -> None:
    # A renal-disease condition raises a renal edge even without a name match.
    base = scorer.score(RENAL_HIGH, {"age": 40, "egfr": 95})  # egfr neutral at 95
    with_ckd = scorer.score(RENAL_HIGH, {"age": 40, "egfr": 95, "conditions": ["CKD stage 4"]})
    assert with_ckd > base


# --- backend selection ---------------------------------------------------------
def test_build_personalizer_without_checkpoint_is_deterministic() -> None:
    p = build_personalizer(None)
    assert isinstance(p, DeterministicPersonalizer)


def test_build_personalizer_missing_file_is_deterministic(tmp_path: Any) -> None:
    p = build_personalizer(str(tmp_path / "missing.ckpt"))
    assert isinstance(p, DeterministicPersonalizer)


def test_build_personalizer_with_checkpoint_selects_gnn(tmp_path: Any) -> None:
    ckpt = tmp_path / "best.ckpt"
    ckpt.write_bytes(b"not-a-real-checkpoint")
    p = build_personalizer(str(ckpt))
    assert isinstance(p, GNNPersonalizer)


def test_gnn_personalizer_falls_back_when_torch_or_ckpt_unavailable(tmp_path: Any) -> None:
    """Without torch/a real checkpoint, the GNN backend degrades to the adapter.

    Asserts the safe-degradation path: even selected, GNNPersonalizer returns a
    valid score (delegating to the deterministic fallback) rather than raising.
    """
    ckpt = tmp_path / "best.ckpt"
    ckpt.write_bytes(b"garbage")
    gnn = GNNPersonalizer(str(ckpt))
    score = gnn.score(RENAL_HIGH, {"age": 80, "egfr": 20})
    assert 0.0 <= score <= 1.0
    assert score == DeterministicPersonalizer().score(RENAL_HIGH, {"age": 80, "egfr": 20})
    assert gnn.score([], {"age": 40}) == 0.0
