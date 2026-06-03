"""Abstract base class for all DDI models."""
from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class DDIModel(nn.Module, abc.ABC):
    @abc.abstractmethod
    def forward(self, batch: dict) -> torch.Tensor:
        """Return logits of shape (B,)."""

    def predict_proba(self, batch: dict) -> np.ndarray:
        logits = self.forward(batch).squeeze(-1)
        return torch.sigmoid(logits).detach().cpu().numpy()

    def save_checkpoint(self, path: Path, epoch: int, metrics: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.state_dict(),
                "metrics": metrics,
                "model_class": self.__class__.__name__,
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: Path, **model_kwargs: Any) -> "DDIModel":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(**model_kwargs)
        model.load_state_dict(ckpt["model_state_dict"])
        return model
