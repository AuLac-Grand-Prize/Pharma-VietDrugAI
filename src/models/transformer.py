"""M5 — Cross-attention Transformer for DDI prediction.

Architecture:
  1. Shared ChemBERTa encoder for both drug SMILES
  2. Cross-attention layers: drug A sequence attends to drug B
  3. [CLS] token of cross-attended output → classifier

Encoder is frozen for the first `freeze_epochs` epochs to prevent
catastrophic forgetting early in training.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import DDIModel


class DDITransformer(DDIModel):
    def __init__(
        self,
        chemberta_model_name: str = "seyonec/ChemBERTa-zinc-base-v1",
        d_model: int = 384,
        nhead: int = 8,
        num_cross_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(chemberta_model_name)
        self.d_model = d_model

        # Cross-attention layers (drug A queries drug B)
        self.cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            for _ in range(num_cross_layers)
        ])
        self.cross_ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, dim_feedforward),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, d_model),
                nn.Dropout(dropout),
            )
            for _ in range(num_cross_layers)
        ])
        self.norm_layers = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_cross_layers)])

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def set_encoder_frozen(self, frozen: bool) -> None:
        for param in self.encoder.parameters():
            param.requires_grad = not frozen

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state  # (B, L, d_model)

    def forward(self, batch: dict) -> torch.Tensor:
        seq_a = self._encode(batch["input_ids_a"], batch["attention_mask_a"])  # (B, L, d)
        seq_b = self._encode(batch["input_ids_b"], batch["attention_mask_b"])  # (B, L, d)

        # Key/value mask for drug B (True = ignore)
        b_key_padding_mask = (batch["attention_mask_b"] == 0)

        # Cross-attention: seq_a queries seq_b
        x = seq_a
        for attn, ffn, norm in zip(self.cross_attn_layers, self.cross_ffn_layers, self.norm_layers):
            attended, _ = attn(x, seq_b, seq_b, key_padding_mask=b_key_padding_mask)
            x = norm(x + attended)
            x = x + ffn(x)

        cls_token = x[:, 0, :]  # (B, d_model)
        return self.head(cls_token).squeeze(-1)


def build_from_config(config: dict) -> DDITransformer:
    return DDITransformer(
        chemberta_model_name=config.get("chemberta_model", "seyonec/ChemBERTa-zinc-base-v1"),
        d_model=config.get("d_model", 384),
        nhead=config.get("nhead", 8),
        num_cross_layers=config.get("num_cross_layers", 2),
        dim_feedforward=config.get("dim_feedforward", 1024),
        dropout=config.get("dropout", 0.1),
    )
