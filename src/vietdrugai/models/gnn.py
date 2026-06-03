"""Graph Neural Network for personalized drug interaction risk scoring.

Architecture: Heterogeneous GNN over (Drug, Condition, Patient) nodes.
Backbone: GraphSAGE — chosen for inductive learning on unseen drugs.
"""

import torch
from torch import nn
from torch_geometric.nn import SAGEConv


class DrugInteractionGNN(nn.Module):
    def __init__(
        self,
        in_dim: int = 512,
        hidden_dim: int = 256,
        out_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            self.convs.append(SAGEConv(dims[i], dims[i + 1]))
        self.dropout = dropout
        self.scorer = nn.Sequential(
            nn.Linear(out_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, drug_pair: torch.Tensor
    ) -> torch.Tensor:
        for conv in self.convs[:-1]:
            x = torch.relu(conv(x, edge_index))
            x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        a, b = x[drug_pair[0]], x[drug_pair[1]]
        return self.scorer(torch.cat([a, b], dim=-1)).squeeze(-1)
