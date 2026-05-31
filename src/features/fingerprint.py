"""
Compute and cache Morgan + MACCS fingerprints for all drugs.

Input:  data/processed/interactions.parquet
Output: data/processed/fingerprints/{drug_id}.npy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def morgan_fp(smiles: str, radius: int = 2, nbits: int = 2048) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(nbits, dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
    return np.array(fp, dtype=np.float32)


def maccs_fp(smiles: str) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(167, dtype=np.float32)
    fp = MACCSkeys.GenMACCSKeys(mol)
    return np.array(fp, dtype=np.float32)


class FingerprintFeaturizer:
    def __init__(self, radius: int = 2, nbits: int = 2048, use_maccs: bool = False) -> None:
        self.radius = radius
        self.nbits = nbits
        self.use_maccs = use_maccs

    def featurize(self, smiles: str) -> np.ndarray:
        if self.use_maccs:
            return maccs_fp(smiles)
        return morgan_fp(smiles, self.radius, self.nbits)

    def featurize_batch(self, smiles_list: list[str]) -> np.ndarray:
        return np.stack([self.featurize(s) for s in smiles_list])


def compute_and_cache(
    df: pd.DataFrame,
    cache_dir: Path,
    radius: int = 2,
    nbits: int = 2048,
    use_maccs: bool = False,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    featurizer = FingerprintFeaturizer(radius=radius, nbits=nbits, use_maccs=use_maccs)

    # Collect unique drugs
    drugs: dict[str, str] = {}
    for _, row in df.iterrows():
        drugs[row["drug_a_id"]] = row["smiles_a"]
        drugs[row["drug_b_id"]] = row["smiles_b"]

    print(f"Computing fingerprints for {len(drugs)} unique drugs...")
    for drug_id, smiles in tqdm(drugs.items(), desc="Fingerprints"):
        out_path = cache_dir / f"{drug_id}.npy"
        if out_path.exists():
            continue
        fp = featurizer.featurize(smiles)
        np.save(out_path, fp)

    print(f"Fingerprints cached → {cache_dir} ({len(drugs)} drugs)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and cache fingerprints")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--nbits", type=int, default=2048)
    parser.add_argument("--use-maccs", action="store_true")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    df = pd.read_parquet(processed_dir / "interactions.parquet")
    compute_and_cache(
        df,
        cache_dir=processed_dir / "fingerprints",
        radius=args.radius,
        nbits=args.nbits,
        use_maccs=args.use_maccs,
    )


if __name__ == "__main__":
    main()
