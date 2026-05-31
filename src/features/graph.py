"""
Build and cache drug molecular graphs for PyG.

Node features (5-dim): atomic_num_normalized, degree, formal_charge, is_aromatic, num_hs
Edge features (4-dim): one-hot bond type (single, double, triple, aromatic)

Input:  data/processed/interactions.parquet
Output: data/processed/graphs/{drug_id}.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

NODE_FEAT_DIM = 5
EDGE_FEAT_DIM = 4


def smiles_to_graph(smiles: str):
    """Convert SMILES string to a PyG Data object."""
    from rdkit import Chem
    from torch_geometric.data import Data

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Return a minimal single-node graph as fallback
        x = torch.zeros((1, NODE_FEAT_DIM), dtype=torch.float32)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    # Node features
    node_feats = []
    for atom in mol.GetAtoms():
        feat = [
            atom.GetAtomicNum() / 118.0,      # normalized atomic number
            min(atom.GetDegree(), 6) / 6.0,   # normalized degree
            (atom.GetFormalCharge() + 3) / 6.0,  # normalized formal charge
            float(atom.GetIsAromatic()),
            min(atom.GetTotalNumHs(), 4) / 4.0,
        ]
        node_feats.append(feat)
    x = torch.tensor(node_feats, dtype=torch.float32)

    # Edge features (bond type as 4-dim one-hot)
    bond_type_map = {
        Chem.rdchem.BondType.SINGLE:    [1, 0, 0, 0],
        Chem.rdchem.BondType.DOUBLE:    [0, 1, 0, 0],
        Chem.rdchem.BondType.TRIPLE:    [0, 0, 1, 0],
        Chem.rdchem.BondType.AROMATIC:  [0, 0, 0, 1],
    }
    edge_indices = []
    edge_attrs = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        feat = bond_type_map.get(bond.GetBondType(), [1, 0, 0, 0])
        # Add both directions
        edge_indices += [[i, j], [j, i]]
        edge_attrs += [feat, feat]

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def build_drug_graph_dataset(df: pd.DataFrame, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)

    drugs: dict[str, str] = {}
    for _, row in df.iterrows():
        drugs[row["drug_a_id"]] = row["smiles_a"]
        drugs[row["drug_b_id"]] = row["smiles_b"]

    print(f"Building molecular graphs for {len(drugs)} unique drugs...")
    for drug_id, smiles in tqdm(drugs.items(), desc="Graphs"):
        out_path = cache_dir / f"{drug_id}.pt"
        if out_path.exists():
            continue
        g = smiles_to_graph(smiles)
        torch.save(g, out_path)

    print(f"Graphs cached → {cache_dir} ({len(drugs)} drugs)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and cache molecular graphs")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    df = pd.read_parquet(processed_dir / "interactions.parquet")
    build_drug_graph_dataset(df, cache_dir=processed_dir / "graphs")


if __name__ == "__main__":
    main()
