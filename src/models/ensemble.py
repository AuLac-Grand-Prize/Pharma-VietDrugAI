"""M6 — Stacking ensemble.

Level-0: MLP + GNN-GCN + Bilinear component predictions.
Level-1: Logistic regression meta-learner trained on val-set OOF probabilities.

At inference time, loads component model checkpoints, runs inference, and
feeds predictions to the meta-learner. The ensemble DDIModel.forward() expects
batch["component_probas"] (B, n_components) pre-computed.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from src.models.base import DDIModel


class DDIEnsemble(DDIModel):
    def __init__(
        self,
        component_model_names: list[str],
        results_dir: Path,
        meta_C: float = 1.0,
    ) -> None:
        super().__init__()
        self.component_model_names = component_model_names
        self.results_dir = Path(results_dir)
        self.meta_C = meta_C
        self.meta_learner: LogisticRegression | None = None
        # Dummy parameter so optimizer/state_dict work
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def fit_meta_learner(self, val_probas: np.ndarray, val_labels: np.ndarray) -> None:
        """Train the meta-learner on OOF validation probabilities."""
        self.meta_learner = LogisticRegression(C=self.meta_C, max_iter=1000, random_state=42)
        self.meta_learner.fit(val_probas, val_labels)

    def forward(self, batch: dict) -> torch.Tensor:
        """
        batch["component_probas"]: (B, n_components) tensor of component model probabilities.
        Returns logits (B,) — log-odds from the meta-learner.
        """
        if self.meta_learner is None:
            raise RuntimeError("Meta-learner not fitted. Call fit_meta_learner() or load_checkpoint().")
        probas = batch["component_probas"].cpu().numpy()
        log_odds = self.meta_learner.predict_log_proba(probas)[:, 1]
        return torch.tensor(log_odds, dtype=torch.float32)

    def predict_proba(self, batch: dict) -> np.ndarray:
        if self.meta_learner is None:
            raise RuntimeError("Meta-learner not fitted.")
        probas = batch["component_probas"].cpu().numpy()
        return self.meta_learner.predict_proba(probas)[:, 1]

    def load_oof_probas(self) -> tuple[np.ndarray, np.ndarray]:
        """Load OOF val probabilities from all component models and their shared labels."""
        proba_list = []
        labels = None
        for name in self.component_model_names:
            proba_path = self.results_dir / name / "val_probas.npy"
            label_path = self.results_dir / name / "val_labels.npy"
            if not proba_path.exists():
                raise FileNotFoundError(
                    f"OOF probabilities not found: {proba_path}. "
                    f"Train model '{name}' before the ensemble."
                )
            proba_list.append(np.load(proba_path))
            if labels is None and label_path.exists():
                labels = np.load(label_path)
        stacked = np.column_stack(proba_list)
        return stacked, labels

    def save_checkpoint(self, path: Path, epoch: int, metrics: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save meta-learner separately as pkl; save state_dict for the dummy param
        meta_path = path.parent / "meta_learner.pkl"
        with open(meta_path, "wb") as f:
            pickle.dump(self.meta_learner, f)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.state_dict(),
                "metrics": metrics,
                "model_class": self.__class__.__name__,
                "component_model_names": self.component_model_names,
                "meta_C": self.meta_C,
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: Path, **model_kwargs: Any) -> "DDIEnsemble":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            component_model_names=ckpt.get("component_model_names", model_kwargs.get("component_model_names", [])),
            results_dir=model_kwargs.get("results_dir", Path("experiments/results")),
            meta_C=ckpt.get("meta_C", 1.0),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        meta_path = Path(path).parent / "meta_learner.pkl"
        if meta_path.exists():
            with open(meta_path, "rb") as f:
                model.meta_learner = pickle.load(f)
        return model


def build_from_config(config: dict) -> DDIEnsemble:
    return DDIEnsemble(
        component_model_names=config.get("component_model_names", ["mlp", "gnn_gcn", "bilinear"]),
        results_dir=Path(config.get("results_dir", "experiments/results")),
        meta_C=config.get("meta_C", 1.0),
    )
