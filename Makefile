.PHONY: install dev test lint format services-up services-down seed train clean help \
        research-env research-data research-features research-train-all research-eval-all \
        research-summarize research-clean

PYTHON    ?= python3.11
VENV      ?= .venv
PORT      ?= 8001
DATA_MODE ?= synthetic

# --- Service (FastAPI) ---
install:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install -U pip
	$(VENV)/bin/pip install -e ".[dev]"

dev:
	$(VENV)/bin/uvicorn vietdrugai.api.main:app --reload --host 0.0.0.0 --port $(PORT)

test:
	$(VENV)/bin/pytest

lint:
	$(VENV)/bin/ruff check src tests
	$(VENV)/bin/mypy src

format:
	$(VENV)/bin/ruff format src tests
	$(VENV)/bin/ruff check --fix src tests

services-up:
	docker compose up -d neo4j postgres redis

services-down:
	docker compose down

seed:
	$(VENV)/bin/python scripts/build_graph.py --source data/raw/seed_500/

train:
	$(VENV)/bin/python scripts/train_gnn.py

clean:
	rm -rf $(VENV) .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov

# --- ML research (DDI prediction, hợp nhất từ nhánh kaggle) ---
research-env:
	@echo "=== Step 1: Install PyTorch + PyG (CUDA 12.4 wheels) ==="
	@echo "  pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124"
	@echo "  pip install torch-scatter torch-sparse torch-geometric -f https://data.pyg.org/whl/torch-2.6.0+cu124.html"
	@echo "=== Step 2: pip install -r requirements.txt ==="

research-data:
	PYTHONPATH=$(shell pwd) python src/data/download.py --mode $(DATA_MODE)
	PYTHONPATH=$(shell pwd) python src/data/preprocess.py
	PYTHONPATH=$(shell pwd) python src/data/splits.py

research-features:
	PYTHONPATH=$(shell pwd) python src/features/fingerprint.py
	PYTHONPATH=$(shell pwd) python src/features/graph.py
	PYTHONPATH=$(shell pwd) python src/features/embed.py

research-train-all:
	bash scripts/run_all.sh

research-eval-all:
	@for cfg in configs/mlp.yaml configs/gnn_gcn.yaml configs/gnn_gat.yaml configs/bilinear.yaml configs/transformer.yaml configs/ensemble.yaml; do \
		echo "=== Evaluating: $$cfg ==="; \
		PYTHONPATH=$(shell pwd) python src/evaluate.py --config "$$cfg"; \
		echo "=== Latency: $$cfg ==="; \
		PYTHONPATH=$(shell pwd) python src/latency.py --config "$$cfg"; \
	done

research-summarize:
	PYTHONPATH=$(shell pwd) python scripts/summarize.py

research-clean:
	rm -rf data/processed experiments/results
