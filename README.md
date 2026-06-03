# VietDrug AI — Personalized drug-interaction engine

> **Engine 1 / 4 of the PharmLink AI platform.**
> Vietnamese pharmaceutical knowledge graph + Graph Neural Network → drug-interaction alerts in < 200 ms.

---

## 1. Problem it solves

Every year, tens of thousands of hospitalizations in Vietnam are caused by drug interactions. Retail pharmacists have no time to look them up manually, especially when a customer buys several products at once. International databases (DrugBank, OpenFDA) do not cover Vietnamese brand drugs and ignore the clinical context of Vietnamese patients.

## 2. Core technology

- **Vietnamese pharmaceutical Knowledge Graph** — 2,000+ active substances × 50,000+ interaction pairs, validated by a Pharmacist Scientific Council over 12 months.
- **Graph Neural Network** (PyTorch Geometric) — personalizes risk based on a 90-day medication history, comorbidities, age, and liver/kidney function.
- **512-dimensional vector embedding** per drug → millisecond lookups even on low-cost tablets.
- **FastAPI** + **Redis cache** + **Neo4j** (graph store) + **PostgreSQL** (metadata).

## 3. Target KPIs

| Metric | Target |
|--------|--------|
| Recall on high-severity interactions | ≥ 95% |
| Precision (false-positive rate) | ≤ 5% |
| p95 latency / query | ≤ 200 ms |
| Vietnamese drug coverage | 2,000+ active substances |

## 4. Directory structure

```
pharma-vietdrugai/
├── src/vietdrugai/
│   ├── api/              # FastAPI app + routes
│   │   ├── main.py
│   │   └── routes/
│   │       ├── interactions.py    # POST /v1/check-interactions
│   │       ├── drugs.py           # GET /v1/drugs/{id}
│   │       └── health.py
│   ├── core/             # Config, logging, exceptions
│   ├── graph/            # Knowledge graph load/query (Neo4j)
│   ├── models/           # GNN model (PyTorch Geometric)
│   ├── services/         # Business logic (interaction checker)
│   ├── data/             # Data loaders, preprocessing
│   └── training/         # GNN training pipeline
├── tests/                # pytest unit + integration
├── notebooks/            # Research notebooks
├── scripts/              # CLI: build_graph.py, train_gnn.py, evaluate.py
└── data/                 # (gitignored) raw + processed datasets
```

### Key modules (working tree)
- `api/main.py` — FastAPI app + lifespan (init logging, version 0.1.0).
- `api/routes/{health,interactions,drugs}.py` — health, check-interactions, drug-metadata endpoints.
- `core/{config,logging}.py` — Settings (env) + structlog.
- `services/interaction_service.py` — `InteractionService`: queries the KG + scoring → `InteractionResult`.
- `graph/knowledge_graph.py` — `KnowledgeGraph`: async Neo4j wrapper (`INTERACTS_WITH` edges).
- `models/gnn.py` — `DrugInteractionGNN` (GraphSAGE 512→256→128, 3 layers).

## 4b. Tech stack & versions

| Layer | Component | Version |
|-------|-----------|---------|
| Runtime | Python | ≥ 3.11 |
| API | FastAPI / Uvicorn / Pydantic | ≥ 0.115 / ≥ 0.32 / ≥ 2.9 |
| ML | PyTorch / PyTorch Geometric | ≥ 2.4 / ≥ 2.6 |
| Graph DB | Neo4j | ≥ 5.24 |
| Metadata | PostgreSQL | 16-alpine |
| Cache | Redis | 7-alpine |
| Logging | structlog | ≥ 24.4 |
| Dev | pytest / ruff / mypy | ≥ 8.3 / ≥ 0.7 / ≥ 1.13 |

## 5. API contract

### `POST /v1/check-interactions`
Body:
```json
{
  "patient_id": "uuid",
  "current_medications": ["amoxicillin-500mg", "metformin-1000mg"],
  "new_medication": "warfarin-5mg",
  "patient_context": {
    "age": 65, "weight_kg": 70, "egfr": 55,
    "conditions": ["type-2-diabetes", "atrial-fibrillation"]
  }
}
```
Response:
```json
{
  "risk_level": "high",
  "interactions": [
    {
      "drug_a": "warfarin",
      "drug_b": "amoxicillin",
      "severity": "moderate",
      "mechanism": "Increased INR due to reduced vitamin K from gut bacteria",
      "clinical_advice": "Monitor INR after 3 days; consider reducing the warfarin dose",
      "reference": "PharmLink Scientific Council — VDB-2024-0123"
    }
  ],
  "personalized_score": 0.78,
  "latency_ms": 142
}
```

## 6. Getting started

### Requirements
- Python 3.11+
- Docker (for Neo4j + PostgreSQL + Redis)
- (Optional) NVIDIA GPU for training

### Setup
```bash
cp .env.example .env
make install       # create venv + install deps
make services-up   # docker-compose: neo4j + postgres + redis
make seed          # load a sample knowledge graph of 500 drugs
make dev           # FastAPI hot-reload at http://localhost:8001
```

### Environment variables (.env)

| Variable | Purpose | Default |
|----------|---------|---------|
| `APP_ENV` / `APP_PORT` / `LOG_LEVEL` | Runtime | development / 8001 / INFO |
| `POSTGRES_DSN` | Async drug-metadata DB | postgresql+asyncpg://pharma:pharma@localhost:5432/vietdrugai |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | Knowledge graph | bolt://localhost:7687 / — / — |
| `REDIS_URL` / `CACHE_TTL_SECONDS` | Response cache | redis://localhost:6379/0 / 300 |
| `MODEL_CHECKPOINT` | GNN checkpoint | runs/best.ckpt |
| `EMBEDDING_DIM` | Embedding dimension | 512 |
| `DEVICE` | torch device | cpu |
| `INTERNAL_API_TOKEN` | Auth secret | — |
| `HUMAN_REVIEW_CONFIDENCE_THRESHOLD` | Expert-review flag threshold | 0.85 |

### Tests
```bash
make test          # pytest + coverage (requires >= 80%)
make lint          # ruff + mypy
make format        # ruff format + fix
```

## 7. Training & evaluation (GNN service)

```bash
make seed          # scripts/build_graph.py --source data/raw/seed_500/
python scripts/build_graph.py --source data/raw/vn_pharmacopoeia/
python scripts/train_gnn.py --epochs 50 --batch-size 64 --device cuda
python scripts/evaluate.py --checkpoint runs/best.ckpt
```

The model is retrained monthly with real-world data (active learning from pharmacist feedback).

## 7b. ML research — DDI prediction (merged from the `kaggle` branch)

The full research harness for predicting drug-drug interactions (DDI) from molecular structure (previously on the `kaggle` branch) has been merged into `main`. The pipeline is config-driven (YAML) + DVC.

**Model catalog** (`src/models/`, trained via `src/train.py` with focal loss):

| ID | Model | Description |
|----|-------|-------------|
| M1 | MLP | Morgan fingerprint 2048-bit → MLP 2048→1024→512→1 |
| M2/M3 | GNN-GCN / GNN-GAT | Molecular graph (node 5-dim, edge 4-dim) → DrugGNNEncoder (3 layers, 256 hidden) |
| M4 | Bilinear | RESCAL factorization: `emb_a^T · U_r · emb_b` |
| M5 | Transformer | ChemBERTa encoder + cross-attention drug A↔B |
| M6 | Ensemble | Stacking with a logistic-regression meta-learner over OOF predictions |

**Feature engineering** (`src/features/`):
- `embed.py` — ChemBERTa-zinc-base-v1: SMILES → [CLS] 384-dim.
- `fingerprint.py` — Morgan (2048-bit, radius=2) + MACCS (167-bit).
- `graph.py` — RDKit SMILES → PyG `Data` (node: atomic_num/degree/charge/aromatic/H, edge: bond-type one-hot).

**Evaluation & latency**:
```bash
python src/train.py --config configs/gnn_gat.yaml
python src/evaluate.py     # High-Severity Recall/Precision, FNR, PR-AUC → metrics.json
python src/latency.py      # P95 latency (warmup 50, timed 500, batch=1)
```
DVC pipeline (`dvc.yaml`): download → preprocess → features → train → evaluate → latency. The output `best.ckpt` is loaded for inference via `MODEL_CHECKPOINT`.

## 8. License & validation

- The knowledge graph is **proprietary intellectual property** of PharmLink AI.
- Every clinical rule is signed off by at least one member of the Pharmacist Scientific Council.
- Disclaimer: the AI supports decision-making and does not replace a pharmacist's judgment — every response carries a `human_review_required` flag when confidence < 0.85.

## 9. Roadmap

- **v0.1** (MVP): 500 drugs, GNN baseline, 90% recall.
- **v0.2**: 2,000 drugs, personalization layer, 95% recall.
- **v1.0**: API-as-a-Service open to hospitals and other startups.

---

## About PharmLink AI

This repository is **Engine 1 / 4** of [**PharmLink AI**](https://github.com/AuLac-Grand-Prize) — Vietnam's *Made-in-Vietnam* pharmaceutical AI platform serving 60,000+ pharmacies and up to 100 million citizens, in service of medication safety and national health-data sovereignty.

**The platform:**
- 💊 **VietDrug AI** — drug-interaction checks *(this repo)*
- 📝 [PrescriptionVision](https://github.com/AuLac-Grand-Prize/Pharma-PrescriptionVision) — handwritten-prescription OCR
- 🤖 [PharmaGPT-VN](https://github.com/AuLac-Grand-Prize/PharmaGPT-VN) — Vietnamese pharma assistant
- 📈 [DemandForecast AI](https://github.com/AuLac-Grand-Prize/Pharma-DemandForecast) — demand forecasting
- 🖥️ [Pharma Portal](https://github.com/AuLac-Grand-Prize/Pharma-Portal) — the pharmacist workspace

**Technology ownership:** the Vietnamese drug-interaction knowledge graph (2,000+ substances × 50,000+ interaction pairs) is proprietary IP, validated over 12 months by the Clinical Pharmacist Scientific Council — not copied from international databases (DrugBank/OpenFDA are used as reference baselines only).

> **Disclaimer:** PharmLink AI augments pharmacists — it does not replace them. Every clinical decision rests with a licensed pharmacist; outputs are validated by the Vietnamese Clinical Pharmacist Scientific Council.
