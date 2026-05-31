"""
Evaluate a trained DDI model on the test set.

Computes all 5 target metrics:
  - High-Severity Recall    = TP_severe / (TP_severe + FN_severe)
  - High-Severity Precision = TP_severe / (TP_severe + FP_severe)
  - False Negative Rate     = FN_all / (FN_all + TP_all)
  - PR-AUC                  = sklearn average_precision_score
  - (P95 Latency computed separately by latency.py)

Writes:  experiments/results/{model_name}/metrics.json

Usage:
    PYTHONPATH=. python src/evaluate.py --config configs/mlp.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.train import build_model, load_config, move_batch, set_seeds


def compute_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    y_severity: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    y_pred = (y_proba >= threshold).astype(int)

    # All-pair metrics
    tp_all = int(((y_pred == 1) & (y_true == 1)).sum())
    fn_all = int(((y_pred == 0) & (y_true == 1)).sum())
    fnr = fn_all / (fn_all + tp_all) if (fn_all + tp_all) > 0 else 0.0
    pr_auc = float(average_precision_score(y_true, y_proba)) if y_true.sum() > 0 else 0.0

    # High-severity metrics (severity == 2 in SEVERITY_TO_INT)
    high_mask = (y_severity == 2)
    hs_true = y_true[high_mask]
    hs_pred = y_pred[high_mask]

    tp_hs = int(((hs_pred == 1) & (hs_true == 1)).sum())
    fn_hs = int(((hs_pred == 0) & (hs_true == 1)).sum())
    fp_hs = int(((hs_pred == 1) & (hs_true == 0)).sum())

    hs_recall = tp_hs / (tp_hs + fn_hs) if (tp_hs + fn_hs) > 0 else 0.0
    hs_precision = tp_hs / (tp_hs + fp_hs) if (tp_hs + fp_hs) > 0 else 0.0

    return {
        "hs_recall": round(hs_recall, 6),
        "hs_precision": round(hs_precision, 6),
        "fnr": round(fnr, 6),
        "pr_auc": round(pr_auc, 6),
        "n_test": int(len(y_true)),
        "n_high_severity": int(high_mask.sum()),
        "threshold": threshold,
    }


@torch.no_grad()
def run_inference(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_probas, all_labels, all_severities = [], [], []
    for batch in loader:
        batch = move_batch(batch, device)
        logits = model(batch)
        probas = torch.sigmoid(logits).cpu().numpy()
        all_probas.append(probas)
        all_labels.append(batch["label"].cpu().numpy())
        all_severities.append(batch["severity"].cpu().numpy())
    return np.concatenate(all_probas), np.concatenate(all_labels), np.concatenate(all_severities)


def run_ensemble_inference(model, config: dict, data_dir: Path, results_dir: Path, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load component OOF test probabilities and run meta-learner."""
    import pandas as pd
    from src.data.dataset import get_dataloader

    test_df = pd.read_parquet(data_dir / "test.parquet")
    component_names = config.get("component_model_names", ["mlp", "gnn_gcn", "bilinear"])

    # Run each component model on the test set
    component_probas = []
    for comp_name in component_names:
        comp_config_path = Path("configs") / f"{comp_name}.yaml"
        comp_config = load_config(str(comp_config_path))
        comp_model = build_model(comp_config)
        ckpt_path = results_dir / comp_name / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Component model checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        comp_model.load_state_dict(ckpt["model_state_dict"])
        comp_model = comp_model.to(device)
        comp_loader = get_dataloader(test_df, comp_config["model_type"], data_dir, comp_config, shuffle=False)
        comp_probas, labels, severities = run_inference(comp_model, comp_loader, device)
        component_probas.append(comp_probas)

    stacked = np.column_stack(component_probas)
    meta_probas = model.meta_learner.predict_proba(stacked)[:, 1]
    return meta_probas, labels, severities


def evaluate(config_path: str, threshold: float = 0.5) -> dict:
    config = load_config(config_path)
    set_seeds(config.get("seed", 42))

    device_str = config.get("device", "cuda")
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")

    data_dir = Path(config["data_dir"])
    results_dir = Path(config["results_dir"])
    model_name = config["model_name"]
    model_type = config["model_type"]
    out_dir = results_dir / model_name
    ckpt_path = out_dir / "best.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run train.py first.")

    model = build_model(config)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')} (val PR-AUC: {ckpt.get('metrics', {}).get('val_pr_auc', '?'):.4f})")

    if model_type == "ensemble":
        probas, labels, severities = run_ensemble_inference(model, config, data_dir, results_dir, device)
    else:
        test_df = pd.read_parquet(data_dir / "test.parquet")
        from src.data.dataset import get_dataloader
        test_loader = get_dataloader(test_df, model_type, data_dir, config, shuffle=False)
        probas, labels, severities = run_inference(model, test_loader, device)

    metrics = compute_metrics(labels, probas, severities, threshold=threshold)
    metrics["model_name"] = model_name

    # Check gates
    passes_hs_recall = metrics["hs_recall"] >= 0.85
    passes_fnr = metrics["fnr"] <= 0.15
    metrics["passes_hs_recall_gate"] = passes_hs_recall
    metrics["passes_fnr_gate"] = passes_fnr

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*50}")
    print(f"Model: {model_name}")
    print(f"  HS Recall:    {metrics['hs_recall']:.4f}  {'✓' if passes_hs_recall else '✗'} (gate ≥ 0.85)")
    print(f"  HS Precision: {metrics['hs_precision']:.4f}")
    print(f"  FNR:          {metrics['fnr']:.4f}  {'✓' if passes_fnr else '✗'} (gate ≤ 0.15)")
    print(f"  PR-AUC:       {metrics['pr_auc']:.4f}")
    print(f"  n_test:       {metrics['n_test']}")
    print(f"Metrics saved → {metrics_path}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained DDI model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    evaluate(args.config, threshold=args.threshold)


if __name__ == "__main__":
    main()
