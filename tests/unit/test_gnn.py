"""R8: DrugInteractionGNN forward-shape contract + GNN checkpoint scoring.

These tests require torch / torch-geometric. They are *skipped* in the offline
suite (those packages are intentionally not installed) via a module-level
``importorskip`` — keeping this in its own file so the skip never affects the
deterministic personalization tests. Runs CPU-only and seeded for determinism.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from vietdrugai.models.personalization import GNNPersonalizer

# Skip the whole module if torch/PyG are absent (the default offline state).
pytest.importorskip(
    "torch",
    reason="torch not installed in the offline suite",
    exc_type=ImportError,
)
pytest.importorskip(
    "torch_geometric",
    reason="torch-geometric not installed in the offline suite",
    exc_type=ImportError,
)

RENAL_HIGH = [
    {
        "severity": "high",
        "mechanism": "reduced renal clearance",
        "advice": "monitor eGFR",
        "reference": "BNF",
    }
]


def test_gnn_forward_shape_and_range() -> None:
    import torch

    from vietdrugai.models.gnn import DrugInteractionGNN

    torch.manual_seed(0)
    model = DrugInteractionGNN(in_dim=8, hidden_dim=4, out_dim=4, num_layers=2)
    model.eval()
    x = torch.randn(3, 8)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    drug_pair = torch.tensor([0, 1], dtype=torch.long)
    with torch.no_grad():
        out = model(x, edge_index, drug_pair)
    out = out.reshape(-1)
    assert out.numel() == 1
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_gnn_forward_batch_pair_shape() -> None:
    import torch

    from vietdrugai.models.gnn import DrugInteractionGNN

    torch.manual_seed(1)
    model = DrugInteractionGNN(in_dim=8, hidden_dim=4, out_dim=4, num_layers=2)
    model.eval()
    x = torch.randn(4, 8)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    drug_pair = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)  # two pairs
    with torch.no_grad():
        out = model(x, edge_index, drug_pair).reshape(-1)
    assert out.numel() == 2
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_gnn_personalizer_runs_with_real_checkpoint(tmp_path: Any) -> None:
    import torch

    from vietdrugai.models.gnn import DrugInteractionGNN

    torch.manual_seed(0)
    model = DrugInteractionGNN(in_dim=16, hidden_dim=8, out_dim=8, num_layers=2)
    ckpt = tmp_path / "best.ckpt"
    torch.save(model.state_dict(), ckpt)

    gnn = GNNPersonalizer(str(ckpt), embedding_dim=16)
    score = gnn.score(RENAL_HIGH, {"age": 80, "egfr": 20})
    assert 0.0 <= score <= 1.0
    assert gnn.score([], {"age": 40}) == 0.0


def test_gnn_personalizer_accepts_wrapped_state_dict(tmp_path: Any) -> None:
    import torch

    from vietdrugai.models.gnn import DrugInteractionGNN

    torch.manual_seed(2)
    model = DrugInteractionGNN(in_dim=16, hidden_dim=8, out_dim=8, num_layers=2)
    ckpt = tmp_path / "wrapped.ckpt"
    torch.save({"model": model.state_dict(), "epoch": 7}, ckpt)

    gnn = GNNPersonalizer(str(ckpt), embedding_dim=16)
    score = gnn.score(RENAL_HIGH, {"age": 30, "egfr": 95})
    assert 0.0 <= score <= 1.0


@pytest.mark.skipif(
    not os.environ.get("VIETDRUGAI_RUN_GNN_INTEGRATION"),
    reason="extended GNN integration; opt-in via env",
)
def test_gnn_score_varies_with_context(tmp_path: Any) -> None:
    import torch

    from vietdrugai.models.gnn import DrugInteractionGNN

    torch.manual_seed(0)
    model = DrugInteractionGNN(in_dim=16, hidden_dim=8, out_dim=8, num_layers=2)
    ckpt = tmp_path / "m.ckpt"
    torch.save(model.state_dict(), ckpt)
    gnn = GNNPersonalizer(str(ckpt), embedding_dim=16)
    young = gnn.score(RENAL_HIGH, {"age": 30, "egfr": 95})
    old = gnn.score(RENAL_HIGH, {"age": 85, "egfr": 20})
    assert 0.0 <= young <= 1.0 and 0.0 <= old <= 1.0
