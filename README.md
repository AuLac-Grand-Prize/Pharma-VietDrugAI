# VietDrug AI — Engine kiểm tra tương tác thuốc cá nhân hóa

> **Engine 1 / 4 của nền tảng PharmLink AI.**
> Knowledge graph dược phẩm Việt Nam + Graph Neural Network → cảnh báo tương tác thuốc trong < 200 ms.

---

## 1. Vấn đề giải quyết

Mỗi năm hàng chục nghìn ca nhập viện tại Việt Nam có nguyên nhân từ tương tác thuốc. Dược sĩ bán lẻ không có thời gian tra cứu thủ công, đặc biệt khi khách mua nhiều loại. Các database quốc tế (DrugBank, OpenFDA) không bao phủ thuốc biệt dược Việt Nam và không tính tới context lâm sàng người Việt.

## 2. Công nghệ lõi

- **Knowledge Graph dược phẩm Việt Nam** — 2.000+ hoạt chất × 50.000+ cặp tương tác do Hội đồng Khoa học Dược sĩ thẩm định trong 12 tháng.
- **Graph Neural Network** (PyTorch Geometric) — cá nhân hóa rủi ro theo lịch sử dùng thuốc 90 ngày, bệnh nền, độ tuổi, chức năng gan/thận.
- **Vector embedding 512 chiều** mỗi thuốc → tra cứu millisecond ngay cả trên tablet giá rẻ.
- **FastAPI** + **Redis cache** + **Neo4j** lưu graph + **PostgreSQL** lưu metadata.

## 3. KPIs mục tiêu

| Chỉ số | Mục tiêu |
|--------|----------|
| Recall tương tác mức độ nguy hiểm | ≥ 95% |
| Precision (false positive rate) | ≤ 5% |
| p95 latency / query | ≤ 200 ms |
| Coverage thuốc Việt Nam | 2.000+ hoạt chất |

## 4. Cấu trúc thư mục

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

### Module chính (working tree)
- `api/main.py` — FastAPI app + lifespan (init logging, version 0.1.0).
- `api/routes/{health,interactions,drugs}.py` — endpoint health, check-interactions, drug metadata.
- `core/{config,logging}.py` — Settings (env) + structlog.
- `services/interaction_service.py` — `InteractionService`: query KG + scoring → `InteractionResult`.
- `graph/knowledge_graph.py` — `KnowledgeGraph`: async Neo4j wrapper (cạnh `INTERACTS_WITH`).
- `models/gnn.py` — `DrugInteractionGNN` (GraphSAGE 512→256→128, 3 layer).

## 4b. Tech stack & phiên bản

| Lớp | Thành phần | Phiên bản |
|-----|-----------|-----------|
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
      "mechanism": "Tăng INR do giảm vitamin K từ vi khuẩn ruột",
      "clinical_advice": "Theo dõi INR sau 3 ngày, cân nhắc giảm liều warfarin",
      "reference": "Hội đồng KH PharmLink — VDB-2024-0123"
    }
  ],
  "personalized_score": 0.78,
  "latency_ms": 142
}
```

## 6. Khởi chạy

### Yêu cầu
- Python 3.11+
- Docker (cho Neo4j + PostgreSQL + Redis)
- (Tùy chọn) GPU NVIDIA cho training

### Setup
```bash
cp .env.example .env
make install       # tạo venv + cài deps
make services-up   # docker-compose: neo4j + postgres + redis
make seed          # nạp knowledge graph mẫu 500 thuốc
make dev           # FastAPI hot-reload tại http://localhost:8001
```

### Biến môi trường (.env)

| Biến | Mục đích | Mặc định |
|------|----------|----------|
| `APP_ENV` / `APP_PORT` / `LOG_LEVEL` | Runtime | development / 8001 / INFO |
| `POSTGRES_DSN` | Async drug metadata DB | postgresql+asyncpg://pharma:pharma@localhost:5432/vietdrugai |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | Knowledge graph | bolt://localhost:7687 / — / — |
| `REDIS_URL` / `CACHE_TTL_SECONDS` | Cache response | redis://localhost:6379/0 / 300 |
| `MODEL_CHECKPOINT` | Checkpoint GNN | runs/best.ckpt |
| `EMBEDDING_DIM` | Chiều embedding | 512 |
| `DEVICE` | torch device | cpu |
| `INTERNAL_API_TOKEN` | Secret xác thực | — |
| `HUMAN_REVIEW_CONFIDENCE_THRESHOLD` | Ngưỡng cờ review chuyên gia | 0.85 |

### Test
```bash
make test          # pytest + coverage (yêu cầu >= 80%)
make lint          # ruff + mypy
make format        # ruff format + fix
```

## 7. Training & evaluation (service GNN)

```bash
make seed          # scripts/build_graph.py --source data/raw/seed_500/
python scripts/build_graph.py --source data/raw/vn_pharmacopoeia/
python scripts/train_gnn.py --epochs 50 --batch-size 64 --device cuda
python scripts/evaluate.py --checkpoint runs/best.ckpt
```

Mô hình được retrain định kỳ hàng tháng với dữ liệu thực tế (active learning từ feedback dược sĩ).

## 7b. ML research — DDI prediction (hợp nhất từ nhánh `kaggle`)

Toàn bộ harness nghiên cứu dự đoán tương tác thuốc-thuốc (DDI) từ cấu trúc phân tử (trước đây ở nhánh `kaggle`) đã được hợp nhất vào `main`. Pipeline config-driven (YAML) + DVC.

**Danh mục mô hình** (`src/models/`, huấn luyện qua `src/train.py` với focal loss):

| ID | Mô hình | Mô tả |
|----|---------|-------|
| M1 | MLP | Morgan fingerprint 2048-bit → MLP 2048→1024→512→1 |
| M2/M3 | GNN-GCN / GNN-GAT | Molecular graph (node 5-dim, edge 4-dim) → DrugGNNEncoder (3 layer, 256 hidden) |
| M4 | Bilinear | RESCAL phân rã: `emb_a^T · U_r · emb_b` |
| M5 | Transformer | ChemBERTa encoder + cross-attention drug A↔B |
| M6 | Ensemble | Stacking với meta-learner logistic regression trên OOF |

**Feature engineering** (`src/features/`):
- `embed.py` — ChemBERTa-zinc-base-v1: SMILES → [CLS] 384-dim.
- `fingerprint.py` — Morgan (2048-bit, radius=2) + MACCS (167-bit).
- `graph.py` — RDKit SMILES → PyG `Data` (node: atomic_num/degree/charge/aromatic/H, edge: bond type one-hot).

**Đánh giá & latency**:
```bash
python src/train.py --config configs/gnn_gat.yaml
python src/evaluate.py     # High-Severity Recall/Precision, FNR, PR-AUC → metrics.json
python src/latency.py      # P95 latency (warmup 50, timed 500, batch=1)
```
Pipeline DVC (`dvc.yaml`): download → preprocess → features → train → evaluate → latency. Output `best.ckpt` nạp vào inference qua `MODEL_CHECKPOINT`.

## 8. Bản quyền & thẩm định

- Knowledge graph là **tài sản trí tuệ độc quyền** của PharmLink AI.
- Mọi rule lâm sàng đều có chữ ký của ít nhất một thành viên Hội đồng Khoa học Dược sĩ.
- Disclaimer: AI hỗ trợ ra quyết định, không thay thế phán đoán dược sĩ — mọi response có cờ `human_review_required` khi confidence < 0.85.

## 9. Roadmap

- **v0.1** (MVP): 500 thuốc, GNN baseline, recall 90%.
- **v0.2**: 2.000 thuốc, personalization layer, recall 95%.
- **v1.0**: API as a Service mở cho bệnh viện và startup khác.
