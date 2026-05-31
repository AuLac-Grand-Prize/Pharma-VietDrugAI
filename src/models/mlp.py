"""M1 — MLP baseline: concatenated Morgan fingerprints + 3-layer MLP."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.base import DDIModel


class DDIMLP(DDIModel):
    def __init__(
        self,
        fp_dim: int = 2048,
        hidden_dims: tuple[int, ...] = (2048, 1024, 512),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        input_dim = 2 * fp_dim
        layers: list[nn.Module] = []
        in_features = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(in_features, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            in_features = h
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, batch: dict) -> torch.Tensor:
        fp = torch.cat([batch["fp_a"], batch["fp_b"]], dim=1)
        return self.net(fp).squeeze(-1)


def build_from_config(config: dict) -> DDIMLP:
    return DDIMLP(
        fp_dim=config.get("fp_nbits", 2048),
        hidden_dims=tuple(config.get("hidden_dims", [2048, 1024, 512])),
        dropout=config.get("dropout", 0.3),
    )
