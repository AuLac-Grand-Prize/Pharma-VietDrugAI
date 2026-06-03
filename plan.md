# Pharma-VietDrugAI — Model Benchmarking Plan

**Goal:** Identify the best model architecture for Drug-Drug Interaction (DDI) detection on DrugBank, optimized jointly across five metrics:

| Metric | Description |
|---|---|
| High-Severity Recall | True positive rate for severe DDI classes |
| High-Severity Precision | Precision on severe DDI predictions |
| False Negative Rate | Miss rate across all DDI pairs |
| PR-AUC | Area under the precision-recall curve |
| P95 Latency | 95th-percentile inference latency (ms) |

---

## 1. Repository Layout

```
Pharma-VietDrugAI/
├── data/
│   ├── raw/                  # DrugBank DDI download (gitignored)
│   └── processed/            # Featurized splits (gitignored)
├── src/
│   ├── data/
│   │   ├── download.py       # Reproducible DrugBank download script
│   │   ├── preprocess.py     # Cleaning, SMILES parsing, severity labeling
│   │   └── splits.py         # Stratified train/val/test split (fixed seed)
│   ├── features/
│   │   ├── fingerprint.py    # Morgan / MACCS / RDKit fingerprints
│   │   ├── graph.py          # Drug molecular graph construction (PyG)
│   │   └── embed.py          # Pretrained embedding loaders (ChemBERTa, etc.)
│   ├── models/
│   │   ├── base.py           # Abstract DDIModel interface
│   │   ├── mlp.py            # Baseline: concatenated fingerprints + MLP
│   │   ├── gnn.py            # GNN on molecular graphs (GCN / GAT / MPNN)
│   │   ├── bilinear.py       # Bilinear/RESCAL interaction model
│   │   ├── transformer.py    # Cross-attention over drug token sequences
│   │   └── ensemble.py       # Stacking / voting ensemble
│   ├── train.py              # Training loop with early stopping
│   ├── evaluate.py           # Metric computation (all 5 targets)
│   └── latency.py            # P95 latency benchmark (warmup + 500 runs)
├── configs/
│   ├── base.yaml             # Shared hyperparams (seed, batch size, device)
│   ├── mlp.yaml
│   ├── gnn_gcn.yaml
│   ├── gnn_gat.yaml
│   ├── bilinear.yaml
│   ├── transformer.yaml
│   └── ensemble.yaml
├── experiments/
│   └── results/              # JSON metrics per run (gitignored, tracked by DVC)
├── notebooks/
│   └── eda.ipynb             # DrugBank EDA — class imbalance, severity dist.
├── scripts/
│   ├── run_all.sh            # Kick off every experiment sequentially
│   └── summarize.py          # Aggregate results/*/metrics.json → leaderboard.csv
├── requirements.txt
├── Makefile
├── .dvcignore
├── dvc.yaml                  # DVC pipeline (data → features → train → eval)
└── plan.md                   # This file
```

---

## 2. Data Pipeline

### 2.1 DrugBank DDI Dataset

- **Source:** DrugBank full database XML (requires free academic registration) or the pre-extracted DDI CSV from [https://go.drugbank.com/releases/latest](https://go.drugbank.com/releases/latest).
- **Severity labeling:** DrugBank interaction records include severity tags (`major`, `moderate`, `minor`). Map `major` → high-severity (positive class for recall/precision targets).
- **Scale:** ~2.5M drug pairs, ~270k known interactions, ~1200 drugs.

### 2.2 Preprocessing Steps

1. Parse XML / CSV → `(drug_a, drug_b, interaction_type, severity)` tuples.
2. Canonicalize SMILES via RDKit; drop entries where SMILES parse fails.
3. Negative sampling: sample non-interacting pairs at 1:1 ratio (fixed seed).
4. Stratified split by severity: 70% train / 15% val / 15% test, stratified on `(interaction_type, severity)`.
5. Serialize to Parquet for reproducible reloading.

### 2.3 Reproducibility Guarantees

- All random seeds pinned in `configs/base.yaml` (`seed: 42`).
- Splits saved to `data/processed/splits.json` (committed to DVC).
- `download.py` pins the DrugBank release version.

---

## 3. Feature Engineering

| Feature | Used by |
|---|---|
| Morgan fingerprint (radius=2, 2048 bits) | MLP, Bilinear |
| MACCS keys (167 bits) | MLP (ablation) |
| Molecular graph (atoms + bond types) | GNN variants |
| ChemBERTa-77M embeddings | Transformer |

All featurization is deterministic given the same SMILES input and is cached to disk.

---

## 4. Model Designs to Compare

### M1 — MLP Baseline
- Concatenate Morgan FPs for drug A and drug B → 4096-dim.
- 3-layer MLP with BatchNorm + Dropout.
- Binary cross-entropy with class weighting for imbalance.

### M2 — GNN (GCN)
- Per-drug graph through 3-layer GCN → mean pooling → drug embedding.
- Concatenate pair embeddings → MLP head.

### M3 — GNN (GAT)
- Same as M2 but with multi-head graph attention (4 heads).
- Captures atom-level importance.

### M4 — Bilinear / RESCAL
- Drug embeddings (from pretrained ChemBERTa) → bilinear product for each relation type.
- Strong inductive bias for knowledge-graph-style DDI prediction.

### M5 — Cross-Attention Transformer
- Drug SMILES tokenized → per-drug transformer encoder.
- Cross-attention between the two drug sequences → pooled representation → classifier.

### M6 — Ensemble (Stacking)
- Level-0: M1 + M2 + M4 predictions as features.
- Level-1: Logistic regression meta-learner.
- Expected to maximize PR-AUC at the cost of latency.

---

## 5. Training Protocol

- **Loss:** Focal loss (γ=2, α=0.75) to address class imbalance and boost recall on rare high-severity cases.
- **Optimizer:** AdamW, lr=1e-3, weight decay=1e-4.
- **Scheduler:** CosineAnnealingLR, T_max=50 epochs.
- **Early stopping:** Patience=10 on val PR-AUC.
- **Device:** CUDA if available, else CPU.
- **Reproducibility:** `torch.manual_seed`, `numpy.random.seed`, `random.seed` all set from config.

---

## 6. Evaluation Protocol

All metrics computed on the held-out test set after training completes.

```
High-Severity Recall    = TP_severe / (TP_severe + FN_severe)
High-Severity Precision = TP_severe / (TP_severe + FP_severe)
False Negative Rate     = FN_all / (FN_all + TP_all)
PR-AUC                  = sklearn.metrics.average_precision_score
P95 Latency             = np.percentile(latencies_ms, 95)  # 500 inference calls, batch=1
```

Severity threshold for binary classification: 0.5 (swept on val set per model).

Results written to `experiments/results/{model_name}/metrics.json`.

---

## 7. Latency Benchmarking

- Run `src/latency.py` after training: loads best checkpoint, runs 50 warmup passes then 500 timed passes (batch size 1, single drug pair).
- Measures wall-clock time (GPU sync if CUDA).
- P95 latency target: **< 100 ms** for production viability.

---

## 8. Experiment Tracking

- **Local:** `experiments/results/` — one `metrics.json` per run.
- **DVC:** pipeline defined in `dvc.yaml`; push artifacts to DVC remote (local or S3).
- **Leaderboard:** `scripts/summarize.py` outputs `leaderboard.csv` with all 5 metrics per model, sorted by PR-AUC descending.

No MLflow or W&B dependency — keeps the repo self-contained and reproducible offline.

---

## 9. Execution Order

```bash
# 1. Environment
pip install -r requirements.txt

# 2. Data
make data          # download + preprocess + split

# 3. Features
make features      # fingerprints + graphs + embeddings

# 4. Train all models
make train-all     # runs configs/*.yaml sequentially

# 5. Evaluate + latency
make eval-all

# 6. Leaderboard
python scripts/summarize.py
```

Or end-to-end via DVC:
```bash
dvc repro
```

---

## 10. Decision Criteria

After all experiments, select the winning model by:

1. **Must-pass gates:** High-Severity Recall ≥ 0.85, FNR ≤ 0.15, P95 Latency ≤ 100 ms.
2. **Rank remaining models** by PR-AUC descending.
3. **Tie-break** on High-Severity Precision.

If the ensemble clears the latency gate, prefer it; otherwise fall back to the best single model.

---

## 11. Implementation Phases

| Phase | Deliverable | Est. Effort |
|---|---|---|
| P0 | Repo scaffold, data download + preprocess, splits | 1 day |
| P1 | Feature pipeline (FP + graph + embeddings) | 1 day |
| P2 | M1 MLP baseline + evaluation harness | 1 day |
| P3 | M2/M3 GNN variants | 1–2 days |
| P4 | M4 Bilinear + M5 Transformer | 2 days |
| P5 | M6 Ensemble + latency benchmark | 1 day |
| P6 | Leaderboard + DVC pipeline wiring | 0.5 day |
| P7 | Final analysis + README update | 0.5 day |
