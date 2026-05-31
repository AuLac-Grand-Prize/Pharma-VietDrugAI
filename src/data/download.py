"""
Download or generate DDI data.

Modes:
  drugbank  - validate DrugBank file already placed in data/raw/
  synthetic - generate a realistic synthetic DDI dataset (default)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

# 50 real approved drug SMILES (public domain chemical structures)
DRUG_SMILES_POOL = [
    ("aspirin",       "CC(=O)Oc1ccccc1C(=O)O"),
    ("ibuprofen",     "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
    ("caffeine",      "Cn1cnc2c1c(=O)n(c(=O)n2C)C"),
    ("metformin",     "CN(C)C(=N)NC(=N)N"),
    ("atorvastatin",  "CC(C)c1c(C(=O)Nc2ccccc2F)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O"),
    ("warfarin",      "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("omeprazole",    "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
    ("simvastatin",   "CCC(C)(C)C(=O)O[C@@H]1C[C@@H](C)C=C2C=C[C@H](C)[C@H](CC[C@@H]3C[C@@H](O)CC(=O)O3)[C@@H]12"),
    ("metoprolol",    "COCCc1ccc(OCC(O)CNC(C)C)cc1"),
    ("amlodipine",    "CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)C1c1ccccc1Cl"),
    ("lisinopril",    "NCCCC[C@@H](N[C@@H](CCc1ccccc1)C(=O)O)C(=O)N1CCC[C@H]1C(=O)O"),
    ("losartan",      "CCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nnn[nH]2)cc1"),
    ("amoxicillin",   "CC1(C)S[C@@H]2[C@H](NC(=O)[C@@H](N)c3ccc(O)cc3)C(=O)N2[C@H]1C(=O)O"),
    ("ciprofloxacin", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"),
    ("fluoxetine",    "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1"),
    ("sertraline",    "CNC1CCC(c2ccc(Cl)c(Cl)c2)c2ccccc21"),
    ("methotrexate",  "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(CC(=O)NC(CCC(=O)O)C(=O)O)cc1"),
    ("doxorubicin",   "COc1cccc2C(=O)c3c(O)c4C[C@](O)(C(=O)CO)C[C@H](O[C@@H]5C[C@@H](N)[C@@H](O)[C@@H](C)O5)[C@@H]4c(O)c3C(=O)c12"),
    ("tamoxifen",     "CCCc1ccc(/C(=C/CCN(CC)CC)c2ccc(O)cc2)cc1"),
    ("prednisone",    "CC(=O)[C@@H]1CC[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@H]3C(=O)C[C@@]12C"),
    ("clopidogrel",   "COC(=O)[C@@H](c1ccccc1Cl)N1CCc2sccc2C1"),
    ("sildenafil",    "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12"),
    ("albuterol",     "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1"),
    ("acetaminophen", "CC(=O)Nc1ccc(O)cc1"),
    ("naproxen",      "COc1ccc2cc(C(C)C(=O)O)ccc2c1"),
    ("diclofenac",    "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl"),
    ("gabapentin",    "NCC1(CC(=O)O)CCCCC1"),
    ("pregabalin",    "CC(CN)CC(C(=O)O)CC(C)C"),
    ("levothyroxine", "Nc1cc(I)c(Oc2cc(I)c(O)c(I)c2)c(I)c1CC(N)C(=O)O"),
    ("metronidazole", "Cc1ncc([N+](=O)[O-])n1CCO"),
    ("azithromycin",  "CCC1OC(=O)[C@H](C)[C@@H](O[C@@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O)[C@](C)(OC)C[C@@H](C)C(=O)[C@H](C)[C@@H]([N@H+](C)C)CO1"),
    ("clarithromycin","CCC1OC(=O)[C@H](C)[C@@H](O[C@@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O)[C@](C)(OC)C[C@@H](C)C(=O)[C@H](C)[C@@H](N(C)C)[C@@H]1OC"),
    ("amiodarone",    "CCCc1oc2ccccc2c1C(=O)c1ccc(OCCN(CC)CC)c(I)c1I"),
    ("digoxin",       "C[C@@H]1O[C@@H](O[C@@H]2C[C@H](O)[C@@H](O[C@@H]3C[C@H](O)[C@@H](O[C@H]4CC[C@@]5(O)CC[C@H](C6CC[C@]7(C)CC[C@@H](C8CC[C@]9(C)[C@@H](CC[C@@H]%10[C@H]9CC[C@@H]%10C9=CC(=O)OC9)[C@@H]8O)[C@H]7C[C@@H]6O5)[C@@H](C)O4)[C@@H](C)O3)[C@@H](C)O2)[C@H](O)[C@H](O)[C@H]1O"),
    ("insulin",       "CCC(C)C1NC(=O)C(Cc2ccccc2)NC(=O)C(CCC(=O)O)NC(=O)C(CC(C)C)NC(=O)C(NC(=O)C(CO)NC(=O)C(CCC(=O)N)NC(=O)C(CC(=O)N)NC1=O)C(C)O"),
    ("heparin",       "O=C(O)C1OC(OC2OC(C(=O)O)C(OS(=O)(=O)O)C(O)C2NS(=O)(=O)O)C(O)C(OS(=O)(=O)O)C1O"),
    ("morphine",      "OC1=CC=C2C[C@H]3N(C)CC[C@@]45[C@@H]3Oc1c24CC[C@@H]5O"),
    ("codeine",       "COc1ccc2c(c1)C[C@@H]1[C@H](O)CC[C@@]3(CCN1C)[C@@H]2O3"),
    ("fentanyl",      "CCC(=O)N(c1ccccc1)C1CCN(CCc2ccccc2)CC1"),
    ("midazolam",     "Clc1ccc2c(N3CCN=C3)n3c(C)nnc3nc12"),
    ("propofol",      "CC(C)c1cccc(C(C)C)c1O"),
    ("ketamine",      "ClC1(c2ccccc2)CCCNC1=O"),
    ("haloperidol",   "OC1(CCc2ccc(Cl)cc2)CCN(CCCC(=O)c2ccc(F)cc2)CC1"),
    ("risperidone",   "Cc1nc2n(c(=O)c1CCN1CCC(c3nscc3-c3ccc(F)cc3)CC1)CCCC2"),
    ("quetiapine",    "O=C(OCCN1CCN(c2nc3ccccc3sc2)CC1)c1ccccc1"),
    ("lithium",       "[Li+]"),
    ("valproate",     "CCCC(CCC)C(=O)[O-]"),
    ("lamotrigine",   "Nc1nc2cc(Cl)c(Cl)cc2n1-c1ccccc1"),
    ("topiramate",    "CC1(C)OC2COC3(COS(N)(=O)=O)OC1(C2)C3"),
    ("levetiracetam", "CC[C@@H](C(=O)N1CCCC1=O)N"),
]

DDI_TYPES = [
    "increased_bleeding_risk",
    "serotonin_syndrome",
    "QT_prolongation",
    "decreased_efficacy",
    "increased_toxicity",
    "nephrotoxicity",
    "hepatotoxicity",
    "CNS_depression",
    "hypoglycemia",
    "hypertension",
    "hypotension",
    "arrhythmia",
    "myopathy",
    "hyperkalemia",
    "hypokalemia",
    "anticoagulation_reversal",
    "seizure_threshold_decrease",
    "serotonergic_effect",
    "dopaminergic_effect",
    "immunosuppression",
]

SEVERITY_PRIORS = ["major"] * 10 + ["moderate"] * 40 + ["minor"] * 50


def generate_synthetic(output_path: Path, n_positive: int = 50_000, seed: int = 42) -> None:
    rng = random.Random(seed)
    np.random.seed(seed)

    drug_ids = [name for name, _ in DRUG_SMILES_POOL]
    smiles_map = {name: smi for name, smi in DRUG_SMILES_POOL}

    # Generate positive pairs
    positive_rows = []
    seen = set()
    attempts = 0
    while len(positive_rows) < n_positive and attempts < n_positive * 10:
        attempts += 1
        a, b = rng.sample(drug_ids, 2)
        key = tuple(sorted([a, b]))
        if key in seen:
            continue
        seen.add(key)
        itype = rng.choice(DDI_TYPES)
        sev = rng.choice(SEVERITY_PRIORS)
        positive_rows.append({
            "drug_a_id": a,
            "drug_b_id": b,
            "smiles_a": smiles_map[a],
            "smiles_b": smiles_map[b],
            "interaction_type": itype,
            "severity": sev,
            "label": 1,
        })

    # Generate negative pairs (non-interacting)
    negative_rows = []
    attempts = 0
    while len(negative_rows) < len(positive_rows) and attempts < n_positive * 10:
        attempts += 1
        a, b = rng.sample(drug_ids, 2)
        key = tuple(sorted([a, b]))
        if key in seen:
            continue
        seen.add(key)
        negative_rows.append({
            "drug_a_id": a,
            "drug_b_id": b,
            "smiles_a": smiles_map[a],
            "smiles_b": smiles_map[b],
            "interaction_type": "none",
            "severity": "none",
            "label": 0,
        })

    df = pd.DataFrame(positive_rows + negative_rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Synthetic dataset saved: {len(df)} rows → {output_path}")
    print(f"  Positive: {df['label'].sum()}, Negative: {(df['label']==0).sum()}")
    sev_counts = df[df["label"] == 1]["severity"].value_counts().to_dict()
    print(f"  Severity distribution (positives): {sev_counts}")


def validate_drugbank(data_dir: Path) -> Path:
    candidates = list(data_dir.glob("*.xml")) + list(data_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No DrugBank XML or CSV found in {data_dir}. "
            "Download from https://go.drugbank.com/releases/latest and place in data/raw/."
        )
    print(f"Found DrugBank file: {candidates[0]}")
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download or generate DDI data")
    parser.add_argument("--mode", choices=["drugbank", "synthetic"], default="synthetic")
    parser.add_argument("--data-dir", default="data/raw", help="Raw data directory")
    parser.add_argument("--n-positive", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        output_path = data_dir / "synthetic_ddi.csv"
        generate_synthetic(output_path, n_positive=args.n_positive, seed=args.seed)
        meta = {"mode": "synthetic", "source_file": str(output_path), "n_positive": args.n_positive}
    else:
        source_file = validate_drugbank(data_dir)
        meta = {"mode": "drugbank", "source_file": str(source_file)}

    with open(data_dir / "download_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
