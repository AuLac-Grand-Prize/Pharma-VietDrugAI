"""M2/M3 — GNN models: GCN and GAT variants on molecular graphs."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import DDIModel

NODE_FEAT_DIM = 5  # matches src/features/graph.py


class DrugGNNEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        variant: str = "gcn",
        heads: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        from torch_geometric.nn import GATConv, GCNConv

        self.variant = variant
        self.dropout = dropout
        self.convs = nn.ModuleList()

        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            out_ch = hidden_channels if i < num_layers - 1 else out_channels
            if variant == "gcn":
                self.convs.append(GCNConv(in_ch, out_ch))
            elif variant == "gat":
                # Last layer: single head, output = out_ch
                if i < num_layers - 1:
                    self.convs.append(GATConv(in_ch, hidden_channels // heads, heads=heads, dropout=dropout, add_self_loops=False))
                else:
                    self.convs.append(GATConv(hidden_channels, out_ch, heads=1, concat=False, dropout=dropout, add_self_loops=False))
            else:
                raise ValueError(f"Unknown GNN variant: {variant}")

        self.bns = nn.ModuleList([nn.BatchNorm1d(hidden_channels) for _ in range(num_layers - 1)])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        from torch_geometric.nn import global_mean_pool

        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = self.bns[i](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return global_mean_pool(x, batch)


class DDIGNNModel(DDIModel):
    def __init__(
        self,
        node_feat_dim: int = NODE_FEAT_DIM,
        hidden_channels: int = 256,
        out_channels: int = 256,
        num_layers: int = 3,
        variant: str = "gcn",
        heads: int = 4,
        mlp_hidden: tuple[int, ...] = (512, 256),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = DrugGNNEncoder(
            in_channels=node_feat_dim,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            variant=variant,
            heads=heads,
            dropout=dropout,
        )
        # MLP head over concatenated pair embeddings
        mlp_layers: list[nn.Module] = []
        in_features = 2 * out_channels
        for h in mlp_hidden:
            mlp_layers += [nn.Linear(in_features, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            in_features = h
        mlp_layers.append(nn.Linear(in_features, 1))
        self.head = nn.Sequential(*mlp_layers)

    def forward(self, batch: dict) -> torch.Tensor:
        ga = batch["graph_a"]
        gb = batch["graph_b"]
        emb_a = self.encoder(ga.x, ga.edge_index, ga.batch)
        emb_b = self.encoder(gb.x, gb.edge_index, gb.batch)
        return self.head(torch.cat([emb_a, emb_b], dim=1)).squeeze(-1)


def build_from_config(config: dict) -> DDIGNNModel:
    return DDIGNNModel(
        node_feat_dim=NODE_FEAT_DIM,
        hidden_channels=config.get("gnn_hidden", 256),
        out_channels=config.get("gnn_out", 256),
        num_layers=config.get("gnn_layers", 3),
        variant=config.get("gnn_variant", "gcn"),
        heads=config.get("gnn_heads", 4),
        mlp_hidden=tuple(config.get("mlp_hidden", [512, 256])),
        dropout=config.get("dropout", 0.3),
    )
