"""
P95 inference latency benchmark.

Runs 50 warmup passes + 500 timed single-sample (batch=1) passes.
GPU-synchronized timing when CUDA is available.

Usage:
    PYTHONPATH=. python src/latency.py --config configs/mlp.yaml

Appends p95_latency_ms to experiments/results/{model_name}/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.train import build_model, load_config, set_seeds


def _make_single_sample(model_type: str, feature_dir: Path, config: dict) -> dict:
    """Build a minimal batch-size-1 sample for the given model type."""
    if model_type == "mlp":
        nbits = config.get("fp_nbits", 2048)
        return {
            "fp_a": torch.zeros(1, nbits),
            "fp_b": torch.zeros(1, nbits),
            "label": torch.zeros(1),
            "severity": torch.zeros(1, dtype=torch.long),
        }
    elif model_type == "gnn":
        from torch_geometric.data import Batch, Data
        # Minimal single-atom graph
        g = Data(
            x=torch.zeros(1, 5),
            edge_index=torch.zeros(2, 0, dtype=torch.long),
            edge_attr=torch.zeros(0, 4),
        )
        return {
            "graph_a": Batch.from_data_list([g]),
            "graph_b": Batch.from_data_list([g]),
            "label": torch.zeros(1),
            "severity": torch.zeros(1, dtype=torch.long),
        }
    elif model_type == "bilinear":
        embed_dim = config.get("embed_dim", 384)
        return {
            "embed_a": torch.zeros(1, embed_dim),
            "embed_b": torch.zeros(1, embed_dim),
            "relation_id": torch.zeros(1, dtype=torch.long),
            "label": torch.zeros(1),
            "severity": torch.zeros(1, dtype=torch.long),
        }
    elif model_type == "transformer":
        max_len = config.get("max_seq_len", 128)
        return {
            "input_ids_a": torch.ones(1, max_len, dtype=torch.long),
            "attention_mask_a": torch.ones(1, max_len, dtype=torch.long),
            "input_ids_b": torch.ones(1, max_len, dtype=torch.long),
            "attention_mask_b": torch.ones(1, max_len, dtype=torch.long),
            "label": torch.zeros(1),
            "severity": torch.zeros(1, dtype=torch.long),
        }
    elif model_type == "ensemble":
        n_components = len(config.get("component_model_names", ["mlp", "gnn_gcn", "bilinear"]))
        return {
            "component_probas": torch.zeros(1, n_components),
            "label": torch.zeros(1),
            "severity": torch.zeros(1, dtype=torch.long),
        }
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def benchmark(
    model: torch.nn.Module,
    model_type: str,
    feature_dir: Path,
    config: dict,
    device: torch.device,
    warmup: int = 50,
    timed_runs: int = 500,
) -> float:
    model.eval()
    sample = _make_single_sample(model_type, feature_dir, config)
    sample = {k: v.to(device) if hasattr(v, "to") else v for k, v in sample.items()}

    use_cuda = device.type == "cuda"

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(sample)
    if use_cuda:
        torch.cuda.synchronize()

    # Timed runs
    latencies_ms = []
    with torch.no_grad():
        for _ in range(timed_runs):
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(sample)
            if use_cuda:
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return float(np.percentile(latencies_ms, 95))


def run_latency(config_path: str) -> float:
    config = load_config(config_path)
    set_seeds(config.get("seed", 42))

    device_str = config.get("device", "cuda")
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")

    results_dir = Path(config["results_dir"])
    model_name = config["model_name"]
    model_type = config["model_type"]
    data_dir = Path(config["data_dir"])
    out_dir = results_dir / model_name
    ckpt_path = out_dir / "best.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run train.py first.")

    model = build_model(config)

    if model_type == "ensemble":
        # Load meta_learner.pkl
        meta_path = out_dir / "meta_learner.pkl"
        if meta_path.exists():
            import pickle
            with open(meta_path, "rb") as f:
                model.meta_learner = pickle.load(f)
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    model = model.to(device)

    print(f"Benchmarking {model_name} on {device} (50 warmup + 500 timed passes, batch=1)...")
    p95_ms = benchmark(model, model_type, data_dir, config, device)

    gate_ok = p95_ms <= 100.0
    print(f"  P95 Latency: {p95_ms:.2f} ms  {'✓' if gate_ok else '✗'} (gate ≤ 100 ms)")

    # Update metrics.json
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
    else:
        metrics = {"model_name": model_name}

    metrics["p95_latency_ms"] = round(p95_ms, 3)
    metrics["passes_latency_gate"] = gate_ok

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Latency written → {metrics_path}")
    return p95_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="P95 inference latency benchmark")
    parser.add_argument("--config", required=True)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--timed-runs", type=int, default=500)
    args = parser.parse_args()
    run_latency(args.config)


if __name__ == "__main__":
    main()
