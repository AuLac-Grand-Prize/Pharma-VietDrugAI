"""
Preprocess raw DDI data into a clean interactions.parquet file.

Input:  data/raw/synthetic_ddi.csv  OR  data/raw/full_database.xml  OR  data/raw/*.csv
Output: data/processed/interactions.parquet
Schema: [drug_a_id, drug_b_id, smiles_a, smiles_b, interaction_type, severity, label]
"""
from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd


def canonicalize_smiles(smiles: str) -> str | None:
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def parse_synthetic_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"drug_a_id", "drug_b_id", "smiles_a", "smiles_b", "interaction_type", "severity", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    return df


def parse_drugbank_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # DrugBank DDI CSV typically has columns like Drug1_ID, Drug2_ID, Interaction_Description
    # Try common column name variants
    col_map = {}
    for col in df.columns:
        cl = col.lower().replace(" ", "_")
        if "drug1" in cl or "drug_a" in cl or cl == "drug1_id":
            col_map[col] = "drug_a_id"
        elif "drug2" in cl or "drug_b" in cl or cl == "drug2_id":
            col_map[col] = "drug_b_id"
        elif "smiles1" in cl or "smiles_a" in cl:
            col_map[col] = "smiles_a"
        elif "smiles2" in cl or "smiles_b" in cl:
            col_map[col] = "smiles_b"
        elif "description" in cl or "interaction_type" in cl or "interaction" in cl:
            col_map[col] = "interaction_type"
        elif "severity" in cl:
            col_map[col] = "severity"
    df = df.rename(columns=col_map)

    # Fill missing severity with 'minor' as default
    if "severity" not in df.columns:
        df["severity"] = "minor"

    df["label"] = 1  # All DrugBank entries are positive interactions
    return df


def parse_drugbank_xml(xml_path: Path) -> pd.DataFrame:
    print(f"Parsing DrugBank XML: {xml_path} (this may take a few minutes)...")
    ns = "http://www.drugbank.ca"
    tree = ET.parse(xml_path)
    root = tree.getroot()

    severity_map = {"major": "major", "moderate": "moderate", "minor": "minor"}
    rows = []

    for drug in root.findall(f"{{{ns}}}drug"):
        drug_id_el = drug.find(f"{{{ns}}}drugbank-id[@primary='true']")
        if drug_id_el is None:
            continue
        drug_id = drug_id_el.text

        smiles_el = drug.find(f".//{{{ns}}}calculated-properties/{{{ns}}}property[{{{ns}}}kind='SMILES']/{{{ns}}}value")
        smiles = smiles_el.text if smiles_el is not None else None

        for iaction in drug.findall(f".//{{{ns}}}drug-interactions/{{{ns}}}drug-interaction"):
            target_id_el = iaction.find(f"{{{ns}}}drugbank-id")
            desc_el = iaction.find(f"{{{ns}}}description")
            if target_id_el is None:
                continue
            target_id = target_id_el.text
            description = desc_el.text if desc_el is not None else ""

            # Heuristic severity from description text
            dl = description.lower() if description else ""
            if "major" in dl or "serious" in dl or "contraindicated" in dl:
                severity = "major"
            elif "moderate" in dl or "significant" in dl:
                severity = "moderate"
            else:
                severity = "minor"

            rows.append({
                "drug_a_id": drug_id,
                "drug_b_id": target_id,
                "smiles_a": smiles,
                "smiles_b": None,
                "interaction_type": description[:100] if description else "unknown",
                "severity": severity,
                "label": 1,
            })

    return pd.DataFrame(rows)


def negative_sample(positive_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    drug_ids = list(set(positive_df["drug_a_id"].tolist() + positive_df["drug_b_id"].tolist()))
    smiles_lookup = {}
    for _, row in positive_df.iterrows():
        smiles_lookup[row["drug_a_id"]] = row["smiles_a"]
        smiles_lookup[row["drug_b_id"]] = row["smiles_b"]

    positive_pairs = set(
        tuple(sorted([r["drug_a_id"], r["drug_b_id"]]))
        for _, r in positive_df.iterrows()
    )

    n_needed = len(positive_df)
    negative_rows = []
    attempts = 0
    while len(negative_rows) < n_needed and attempts < n_needed * 20:
        attempts += 1
        a, b = rng.sample(drug_ids, 2)
        key = tuple(sorted([a, b]))
        if key in positive_pairs:
            continue
        positive_pairs.add(key)
        negative_rows.append({
            "drug_a_id": a,
            "drug_b_id": b,
            "smiles_a": smiles_lookup.get(a, ""),
            "smiles_b": smiles_lookup.get(b, ""),
            "interaction_type": "none",
            "severity": "none",
            "label": 0,
        })

    return pd.DataFrame(negative_rows)


def preprocess(raw_dir: Path, processed_dir: Path, seed: int = 42) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / "download_meta.json"

    # Determine source
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        mode = meta.get("mode", "synthetic")
        source_file = Path(meta["source_file"])
    else:
        # Auto-detect
        xml_candidates = list(raw_dir.glob("*.xml"))
        csv_candidates = list(raw_dir.glob("*.csv"))
        if xml_candidates:
            mode = "drugbank_xml"
            source_file = xml_candidates[0]
        elif csv_candidates:
            mode = "csv"
            source_file = csv_candidates[0]
        else:
            raise FileNotFoundError(f"No raw data found in {raw_dir}. Run download.py first.")

    print(f"Loading raw data from {source_file} (mode={mode})")

    if mode == "synthetic":
        df = parse_synthetic_csv(source_file)
        # Synthetic data already has negatives embedded
    elif mode == "drugbank_xml":
        df = parse_drugbank_xml(source_file)
    else:
        df = parse_drugbank_csv(source_file)

    # Canonicalize SMILES
    print("Canonicalizing SMILES...")
    df["smiles_a"] = df["smiles_a"].apply(lambda s: canonicalize_smiles(str(s)) if pd.notna(s) else None)
    df["smiles_b"] = df["smiles_b"].apply(lambda s: canonicalize_smiles(str(s)) if pd.notna(s) else None)

    # Drop rows where SMILES parsing failed
    before = len(df)
    df = df.dropna(subset=["smiles_a", "smiles_b"])
    print(f"Dropped {before - len(df)} rows with invalid SMILES. Remaining: {len(df)}")

    # For DrugBank modes (positives only), add negatives
    if mode != "synthetic" and (df["label"] == 1).all():
        print("Adding negative samples...")
        neg_df = negative_sample(df[df["label"] == 1], seed=seed)
        df = pd.concat([df, neg_df], ignore_index=True)

    # Normalize severity column
    sev_map = {"major": "high", "moderate": "medium", "minor": "low", "none": "none"}
    df["severity"] = df["severity"].map(lambda s: sev_map.get(str(s).lower(), "low"))

    # Shuffle
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    out_path = processed_dir / "interactions.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved {len(df)} rows → {out_path}")
    print(f"  Label dist: {df['label'].value_counts().to_dict()}")
    print(f"  Severity dist: {df['severity'].value_counts().to_dict()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw DDI data")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    preprocess(Path(args.raw_dir), Path(args.processed_dir), seed=args.seed)


if __name__ == "__main__":
    main()
