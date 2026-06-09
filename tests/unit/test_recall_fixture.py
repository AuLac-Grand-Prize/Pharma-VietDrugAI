"""R11: high-severity recall on the committed labelled fixture set (offline).

For each labelled pair the mocked KnowledgeGraph returns exactly that edge; the
service classifies risk. Recall is computed for the high-severity class
({high, contraindicated}) against the ground-truth labels and must be >= 0.95.
A false negative here is a missed dangerous interaction — the worst failure mode
this service can have.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.conftest import make_mock_neo4j_driver
from vietdrugai.graph.knowledge_graph import KnowledgeGraph
from vietdrugai.services.interaction_service import InteractionService

HIGH_SEVERITY = {"high", "contraindicated"}


def _service_for_edge(edge: dict[str, Any]) -> InteractionService:
    # Map the fixture's `clinical` fields onto the KG edge shape and serve it.
    driver, _ = make_mock_neo4j_driver([edge])
    return InteractionService(KnowledgeGraph(driver=driver))


async def test_fixture_set_has_enough_labelled_high_pairs(
    labelled_pairs: list[dict[str, Any]],
) -> None:
    assert len(labelled_pairs) >= 15
    high = [p for p in labelled_pairs if p["severity"] in HIGH_SEVERITY]
    assert len(high) >= 10  # a meaningful high-severity population


async def test_high_severity_recall_meets_safety_bar(
    labelled_pairs: list[dict[str, Any]],
) -> None:
    tp = fn = tn = fp = 0
    false_negatives: list[tuple[str, str]] = []

    for pair in labelled_pairs:
        label_high = pair["severity"] in HIGH_SEVERITY
        svc = _service_for_edge(pair)
        result = await svc.check(
            current_meds=[pair["drug_a"]],
            new_med=pair["drug_b"],
            patient_context={"age": 65, "egfr": 60, "conditions": []},
        )
        predicted_high = result.risk_level == "high"

        if label_high and predicted_high:
            tp += 1
        elif label_high and not predicted_high:
            fn += 1
            false_negatives.append((pair["drug_a"], pair["drug_b"]))
        elif not label_high and predicted_high:
            fp += 1
        else:
            tn += 1

    recall = tp / (tp + fn) if (tp + fn) else 1.0
    # Report confusion counts for diagnosis (visible with `pytest -s`).
    print(
        f"[recall] high-severity recall={recall:.4f} "
        f"tp={tp} fn={fn} fp={fp} tn={tn} false_negatives={false_negatives}"
    )

    assert recall >= 0.95, (
        f"high-severity recall {recall:.4f} < 0.95; "
        f"missed dangerous pairs: {false_negatives}"
    )


async def test_bidirectional_recall_order_flipped(
    labelled_pairs: list[dict[str, Any]],
) -> None:
    """Order-flipped high pairs are still detected (R4 safety with R11)."""
    high_pairs = [p for p in labelled_pairs if p["severity"] in HIGH_SEVERITY]
    for pair in high_pairs:
        svc = _service_for_edge(pair)
        # Supply new_medication in the *flipped* position.
        result = await svc.check(
            current_meds=[pair["drug_b"]],
            new_med=pair["drug_a"],
            patient_context={"age": 70, "egfr": 55},
        )
        flipped = f"{pair['drug_b']}->{pair['drug_a']}"
        assert result.risk_level == "high", f"missed flipped pair {flipped}"


@pytest.mark.parametrize("severity", ["high", "contraindicated"])
async def test_each_high_label_classifies_high(severity: str) -> None:
    edge = {
        "drug_a": "x",
        "drug_b": "y",
        "severity": severity,
        "mechanism": "m",
        "advice": "a",
        "reference": "r",
    }
    svc = _service_for_edge(edge)
    res = await svc.check(["x"], "y", {"age": 50})
    assert res.risk_level == "high"
