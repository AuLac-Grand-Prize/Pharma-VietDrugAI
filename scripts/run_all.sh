#!/usr/bin/env bash
# Train, evaluate, and benchmark all 6 DDI models sequentially.
# Ensemble runs last since it depends on M1/M2/M4 checkpoints.
set -euo pipefail

PYTHONPATH="$(pwd)"
export PYTHONPATH

SINGLE_MODELS=(
    configs/mlp.yaml
    configs/gnn_gcn.yaml
    configs/gnn_gat.yaml
    configs/bilinear.yaml
    configs/transformer.yaml
)

echo "========================================================"
echo "  Pharma-VietDrugAI — Full Experiment Run"
echo "========================================================"

for cfg in "${SINGLE_MODELS[@]}"; do
    model_name=$(python -c "import yaml; c=yaml.safe_load(open('$cfg')); print(c['model_name'])")
    echo ""
    echo "-------- Training: $model_name --------"
    python src/train.py --config "$cfg"

    echo "-------- Evaluating: $model_name --------"
    python src/evaluate.py --config "$cfg"

    echo "-------- Latency: $model_name --------"
    python src/latency.py --config "$cfg"
done

echo ""
echo "-------- Training ensemble (requires mlp + gnn_gcn + bilinear) --------"
python src/train.py --config configs/ensemble.yaml
python src/evaluate.py --config configs/ensemble.yaml
python src/latency.py --config configs/ensemble.yaml

echo ""
echo "========================================================"
echo "  All experiments complete. Running summarize..."
echo "========================================================"
python scripts/summarize.py
