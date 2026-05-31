"""
Stratified train/val/test split.

Input:  data/processed/interactions.parquet
Output: data/processed/splits.json
        data/processed/train.parquet
        data/processed/val.parquet
        data/processed/test.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


def stratified_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Stratification key combines interaction type and severity
    strat_key = df["interaction_type"].astype(str) + "__" + df["severity"].astype(str)

    # Handle rare classes: merge singleton classes into 'other'
    counts = strat_key.value_counts()
    rare = counts[counts < 3].index
    strat_key = strat_key.where(~strat_key.isin(rare), other="other__other")

    # First split: peel off test set
    test_frac = 1.0 - train_frac - val_frac
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval_idx, test_idx = next(splitter.split(df, strat_key))

    trainval_df = df.iloc[trainval_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    strat_key_trainval = strat_key.iloc[trainval_idx].reset_index(drop=True)

    # Second split: split trainval into train/val
    val_frac_of_trainval = val_frac / (train_frac + val_frac)
    splitter2 = StratifiedShuffleSplit(n_splits=1, test_size=val_frac_of_trainval, random_state=seed)
    # Re-apply rare class merging on trainval strat key
    counts2 = strat_key_trainval.value_counts()
    rare2 = counts2[counts2 < 2].index
    strat_key_trainval = strat_key_trainval.where(~strat_key_trainval.isin(rare2), other="other__other")

    train_idx, val_idx = next(splitter2.split(trainval_df, strat_key_trainval))
    train_df = trainval_df.iloc[train_idx].reset_index(drop=True)
    val_df = trainval_df.iloc[val_idx].reset_index(drop=True)

    return train_df, val_df, test_df


def run(processed_dir: Path, seed: int = 42) -> None:
    interactions_path = processed_dir / "interactions.parquet"
    if not interactions_path.exists():
        raise FileNotFoundError(f"{interactions_path} not found. Run preprocess.py first.")

    df = pd.read_parquet(interactions_path)
    print(f"Loaded {len(df)} interactions from {interactions_path}")

    train_df, val_df, test_df = stratified_split(df, seed=seed)

    print(f"Split sizes — train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "val.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    # Save index metadata
    splits_meta = {
        "seed": seed,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "label_dist": {
            "train": train_df["label"].value_counts().to_dict(),
            "val": val_df["label"].value_counts().to_dict(),
            "test": test_df["label"].value_counts().to_dict(),
        },
        "severity_dist": {
            "train": train_df["severity"].value_counts().to_dict(),
            "val": val_df["severity"].value_counts().to_dict(),
            "test": test_df["severity"].value_counts().to_dict(),
        },
    }
    with open(processed_dir / "splits.json", "w") as f:
        json.dump(splits_meta, f, indent=2)

    print(f"Saved splits.json, train.parquet, val.parquet, test.parquet → {processed_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified train/val/test split")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(Path(args.processed_dir), seed=args.seed)


if __name__ == "__main__":
    main()
