"""M4 — Factored RESCAL bilinear model for DDI prediction.

score(a, r, b) = emb_a^T @ W_r @ emb_b
W_r is factored as U_r @ V_r^T  (embed_dim × rank each) for memory efficiency.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import DDIModel


class DDIBilinear(DDIModel):
    def __init__(
        self,
        embed_dim: int = 384,
        num_relation_types: int = 20,
        rank: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.rank = rank

        # Factored relation matrices: W_r ≈ U_r @ V_r^T
        self.U = nn.Embedding(num_relation_types, embed_dim * rank)
        self.V = nn.Embedding(num_relation_types, embed_dim * rank)

        # Small projection to reduce raw embeddings before bilinear
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.bias = nn.Parameter(torch.zeros(1))

        nn.init.xavier_uniform_(self.U.weight.view(-1, rank, embed_dim))
        nn.init.xavier_uniform_(self.V.weight.view(-1, rank, embed_dim))

    def forward(self, batch: dict) -> torch.Tensor:
        emb_a = self.dropout(F.normalize(self.proj(batch["embed_a"]), dim=-1))
        emb_b = self.dropout(F.normalize(self.proj(batch["embed_b"]), dim=-1))
        rel_ids = batch["relation_id"]

        B = emb_a.size(0)
        # U_r: (B, embed_dim, rank), V_r: (B, embed_dim, rank)
        U_r = self.U(rel_ids).view(B, self.embed_dim, self.rank)
        V_r = self.V(rel_ids).view(B, self.embed_dim, self.rank)

        # emb_a^T @ U_r: (B, 1, embed_dim) @ (B, embed_dim, rank) → (B, 1, rank)
        a_proj = torch.bmm(emb_a.unsqueeze(1), U_r)  # (B, 1, rank)
        # V_r^T @ emb_b: (B, rank, embed_dim) @ (B, embed_dim, 1) → (B, rank, 1)
        b_proj = torch.bmm(V_r.transpose(1, 2), emb_b.unsqueeze(-1))  # (B, rank, 1)

        # score = a_proj @ b_proj: (B, 1, 1) → squeeze to (B,)
        score = torch.bmm(a_proj, b_proj).squeeze(-1).squeeze(-1) + self.bias
        return score


def build_from_config(config: dict) -> DDIBilinear:
    return DDIBilinear(
        embed_dim=config.get("embed_dim", 384),
        num_relation_types=config.get("num_relation_types", 20),
        rank=config.get("rank", 256),
        dropout=config.get("dropout", 0.2),
    )
