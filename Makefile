PYTHON := PYTHONPATH=$(shell pwd) python
DATA_MODE ?= synthetic

.PHONY: env data features train-all eval-all clean help

help:
	@echo "Targets:"
	@echo "  env        Print PyTorch + PyG install commands"
	@echo "  data       Download/generate data, preprocess, split"
	@echo "  features   Compute fingerprints, graphs, embeddings"
	@echo "  train-all  Train all 6 models"
	@echo "  eval-all   Evaluate + latency benchmark all models"
	@echo "  clean      Remove processed data and results"
	@echo ""
	@echo "Override DATA_MODE=drugbank if you have DrugBank XML at data/raw/"

env:
	@echo "=== Step 1: Install PyTorch + PyG (CUDA 12.4 wheels, compatible with CUDA 13.x) ==="
	@echo "  pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124"
	@echo "  pip install torch-scatter torch-sparse torch-geometric -f https://data.pyg.org/whl/torch-2.6.0+cu124.html"
	@echo ""
	@echo "=== Step 2: Install remaining dependencies ==="
	@echo "  pip install -r requirements.txt"

data:
	$(PYTHON) src/data/download.py --mode $(DATA_MODE)
	$(PYTHON) src/data/preprocess.py
	$(PYTHON) src/data/splits.py

features:
	$(PYTHON) src/features/fingerprint.py
	$(PYTHON) src/features/graph.py
	$(PYTHON) src/features/embed.py

train-all:
	bash scripts/run_all.sh

eval-all:
	@for cfg in configs/mlp.yaml configs/gnn_gcn.yaml configs/gnn_gat.yaml configs/bilinear.yaml configs/transformer.yaml configs/ensemble.yaml; do \
		echo "=== Evaluating: $$cfg ==="; \
		$(PYTHON) src/evaluate.py --config "$$cfg"; \
		echo "=== Latency: $$cfg ==="; \
		$(PYTHON) src/latency.py --config "$$cfg"; \
	done

summarize:
	$(PYTHON) scripts/summarize.py

clean:
	rm -rf data/processed experiments/results
