"""
Compute and cache ChemBERTa embeddings for all drugs.

Uses seyonec/ChemBERTa-zinc-base-v1 from HuggingFace.
[CLS] token embedding (384-dim) is used as the drug representation.

Input:  data/processed/interactions.parquet
Output: data/processed/embeddings/embeddings.npy
        data/processed/embeddings/drug_id_order.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


class ChemBERTaEmbedder:
    def __init__(
        self,
        model_name: str = "seyonec/ChemBERTa-zinc-base-v1",
        device: str = "cpu",
        max_length: int = 128,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.max_length = max_length

    def embed(self, smiles: str) -> np.ndarray:
        return self.embed_batch([smiles])[0]

    def embed_batch(self, smiles_list: list[str], batch_size: int = 32) -> np.ndarray:
        all_embeddings = []
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                out = self.model(**enc)
            # [CLS] token = first token of last_hidden_state
            cls_emb = out.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_emb)
        return np.vstack(all_embeddings).astype(np.float32)


def compute_and_cache(
    df: pd.DataFrame,
    cache_dir: Path,
    model_name: str = "seyonec/ChemBERTa-zinc-base-v1",
    device: str = "cpu",
    batch_size: int = 32,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = cache_dir / "embeddings.npy"
    id_order_path = cache_dir / "drug_id_order.json"

    if embeddings_path.exists() and id_order_path.exists():
        print(f"Embeddings already cached at {cache_dir}. Skipping.")
        return

    # Collect unique drugs
    drugs: dict[str, str] = {}
    for _, row in df.iterrows():
        drugs[row["drug_a_id"]] = row["smiles_a"]
        drugs[row["drug_b_id"]] = row["smiles_b"]

    drug_ids = sorted(drugs.keys())
    smiles_list = [drugs[did] for did in drug_ids]

    print(f"Computing ChemBERTa embeddings for {len(drug_ids)} drugs (device={device})...")
    embedder = ChemBERTaEmbedder(model_name=model_name, device=device)

    all_embs = []
    for i in tqdm(range(0, len(smiles_list), batch_size), desc="Embeddings"):
        batch_smiles = smiles_list[i : i + batch_size]
        embs = embedder.embed_batch(batch_smiles, batch_size=batch_size)
        all_embs.append(embs)

    embeddings = np.vstack(all_embs)
    np.save(embeddings_path, embeddings)
    with open(id_order_path, "w") as f:
        json.dump(drug_ids, f)

    print(f"Embeddings saved: shape={embeddings.shape} → {cache_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute ChemBERTa embeddings")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--model-name", default="seyonec/ChemBERTa-zinc-base-v1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    df = pd.read_parquet(processed_dir / "interactions.parquet")
    compute_and_cache(
        df,
        cache_dir=processed_dir / "embeddings",
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
