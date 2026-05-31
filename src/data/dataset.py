"""
Unified DDI dataset that serves the right batch format for each model type.

Batch dict keys per model_type:
  mlp         : fp_a (B,2048), fp_b (B,2048), label (B,), severity (B,)
  gnn         : graph_a (PyG Data), graph_b (PyG Data), label (B,), severity (B,)
  bilinear    : embed_a (B,384), embed_b (B,384), relation_id (B,), label (B,), severity (B,)
  transformer : input_ids_a (B,L), attention_mask_a (B,L), input_ids_b (B,L), attention_mask_b (B,L),
                label (B,), severity (B,)
  ensemble    : (loads per-model val_probas.npy at dataset construction time)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

SEVERITY_TO_INT = {"high": 2, "medium": 1, "low": 0, "none": 0}


class DDIDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        model_type: str,
        feature_dir: Path,
        config: dict,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.model_type = model_type
        self.feature_dir = Path(feature_dir)
        self.config = config
        self._load_feature_index()

    def _load_feature_index(self) -> None:
        mt = self.model_type
        if mt == "mlp":
            self._fp_cache: dict[str, np.ndarray] = {}
        elif mt == "gnn":
            self._graph_cache: dict[str, Any] = {}
        elif mt in ("bilinear", "transformer"):
            emb_path = self.feature_dir / "embeddings" / "embeddings.npy"
            id_order_path = self.feature_dir / "embeddings" / "drug_id_order.json"
            if emb_path.exists():
                emb_matrix = np.load(emb_path)
                with open(id_order_path) as f:
                    id_order = json.load(f)
                self._emb_index = {drug_id: i for i, drug_id in enumerate(id_order)}
                self._emb_matrix = emb_matrix
            else:
                self._emb_index = {}
                self._emb_matrix = np.zeros((0, 384), dtype=np.float32)

            if mt == "transformer":
                from transformers import AutoTokenizer
                model_name = self.config.get("chemberta_model", "seyonec/ChemBERTa-zinc-base-v1")
                self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                self._max_seq_len = self.config.get("max_seq_len", 128)

            if mt == "bilinear":
                # Build relation type → int mapping from dataset
                all_types = self.df["interaction_type"].unique().tolist()
                self._rel_map = {t: i for i, t in enumerate(sorted(all_types))}

    def _load_fingerprint(self, drug_id: str, smiles: str) -> np.ndarray:
        if drug_id in self._fp_cache:
            return self._fp_cache[drug_id]
        fp_path = self.feature_dir / "fingerprints" / f"{drug_id}.npy"
        if fp_path.exists():
            fp = np.load(fp_path).astype(np.float32)
        else:
            fp = _compute_morgan_fp(smiles, self.config.get("fp_radius", 2), self.config.get("fp_nbits", 2048))
        self._fp_cache[drug_id] = fp
        return fp

    def _load_graph(self, drug_id: str, smiles: str) -> Any:
        if drug_id in self._graph_cache:
            return self._graph_cache[drug_id]
        graph_path = self.feature_dir / "graphs" / f"{drug_id}.pt"
        if graph_path.exists():
            g = torch.load(graph_path, weights_only=False)
        else:
            from src.features.graph import smiles_to_graph
            g = smiles_to_graph(smiles)
        self._graph_cache[drug_id] = g
        return g

    def _get_embedding(self, drug_id: str) -> np.ndarray:
        if drug_id in self._emb_index:
            return self._emb_matrix[self._emb_index[drug_id]].astype(np.float32)
        return np.zeros(384, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        label = float(row["label"])
        severity = SEVERITY_TO_INT.get(str(row.get("severity", "none")), 0)
        mt = self.model_type

        if mt == "mlp":
            fp_a = self._load_fingerprint(row["drug_a_id"], row["smiles_a"])
            fp_b = self._load_fingerprint(row["drug_b_id"], row["smiles_b"])
            return {
                "fp_a": torch.from_numpy(fp_a),
                "fp_b": torch.from_numpy(fp_b),
                "label": torch.tensor(label, dtype=torch.float32),
                "severity": torch.tensor(severity, dtype=torch.long),
            }
        elif mt == "gnn":
            graph_a = self._load_graph(row["drug_a_id"], row["smiles_a"])
            graph_b = self._load_graph(row["drug_b_id"], row["smiles_b"])
            return {
                "graph_a": graph_a,
                "graph_b": graph_b,
                "label": torch.tensor(label, dtype=torch.float32),
                "severity": torch.tensor(severity, dtype=torch.long),
            }
        elif mt == "bilinear":
            emb_a = self._get_embedding(row["drug_a_id"])
            emb_b = self._get_embedding(row["drug_b_id"])
            rel_id = self._rel_map.get(str(row["interaction_type"]), 0)
            return {
                "embed_a": torch.from_numpy(emb_a),
                "embed_b": torch.from_numpy(emb_b),
                "relation_id": torch.tensor(rel_id, dtype=torch.long),
                "label": torch.tensor(label, dtype=torch.float32),
                "severity": torch.tensor(severity, dtype=torch.long),
            }
        elif mt == "transformer":
            enc_a = self._tokenizer(
                row["smiles_a"],
                max_length=self._max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            enc_b = self._tokenizer(
                row["smiles_b"],
                max_length=self._max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return {
                "input_ids_a": enc_a["input_ids"].squeeze(0),
                "attention_mask_a": enc_a["attention_mask"].squeeze(0),
                "input_ids_b": enc_b["input_ids"].squeeze(0),
                "attention_mask_b": enc_b["attention_mask"].squeeze(0),
                "label": torch.tensor(label, dtype=torch.float32),
                "severity": torch.tensor(severity, dtype=torch.long),
            }
        else:
            raise ValueError(f"Unknown model_type: {mt}")


def _compute_morgan_fp(smiles: str, radius: int = 2, nbits: int = 2048) -> np.ndarray:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(nbits, dtype=np.float32)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
        return np.array(fp, dtype=np.float32)
    except Exception:
        return np.zeros(nbits, dtype=np.float32)


def gnn_collate_fn(batch: list[dict]) -> dict:
    """Collate GNN batches: merge individual PyG Data objects into two Batch objects."""
    from torch_geometric.data import Batch
    graphs_a = [item["graph_a"] for item in batch]
    graphs_b = [item["graph_b"] for item in batch]
    labels = torch.stack([item["label"] for item in batch])
    severities = torch.stack([item["severity"] for item in batch])
    return {
        "graph_a": Batch.from_data_list(graphs_a),
        "graph_b": Batch.from_data_list(graphs_b),
        "label": labels,
        "severity": severities,
    }


def get_dataloader(
    df: pd.DataFrame,
    model_type: str,
    feature_dir: Path,
    config: dict,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    dataset = DDIDataset(df, model_type, feature_dir, config)
    collate_fn = gnn_collate_fn if model_type == "gnn" else None
    batch_size = config.get("batch_size", 256)
    # Reduce batch size for transformer due to memory
    if model_type == "transformer":
        batch_size = min(batch_size, 32)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=False,
    )
