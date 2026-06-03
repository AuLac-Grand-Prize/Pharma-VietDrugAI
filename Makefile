.PHONY: install dev test lint format services-up services-down seed train clean

PYTHON ?= python3.11
VENV   ?= .venv
PORT   ?= 8001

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
