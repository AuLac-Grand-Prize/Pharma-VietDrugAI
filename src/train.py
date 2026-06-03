"""
Unified training loop for all DDI model types.

Usage:
    PYTHONPATH=. python src/train.py --config configs/mlp.yaml

Outputs (to experiments/results/{model_name}/):
    best.pt         — best checkpoint by val PR-AUC
    val_probas.npy  — OOF validation probabilities (for ensemble)
    val_labels.npy  — validation labels
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score
from tqdm import tqdm


# ── Config ──────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    base_path = Path(config_path).parent / "base.yaml"
    with open(base_path) as f:
        base = yaml.safe_load(f)
    with open(config_path) as f:
        override = yaml.safe_load(f)
    return {**base, **override}


# ── Reproducibility ──────────────────────────────────────────────────────────

def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Loss ─────────────────────────────────────────────────────────────────────

def focal_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0, alpha: float = 0.75) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = torch.exp(-bce)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * (1.0 - p_t) ** gamma * bce).mean()


# ── Model factory ────────────────────────────────────────────────────────────

def build_model(config: dict) -> torch.nn.Module:
    mtype = config["model_type"]
    if mtype == "mlp":
        from src.models.mlp import build_from_config
    elif mtype == "gnn":
        from src.models.gnn import build_from_config
    elif mtype == "bilinear":
        from src.models.bilinear import build_from_config
    elif mtype == "transformer":
        from src.models.transformer import build_from_config
    elif mtype == "ensemble":
        from src.models.ensemble import build_from_config
    else:
        raise ValueError(f"Unknown model_type: {mtype}")
    return build_from_config(config)


# ── Training utils ────────────────────────────────────────────────────────────

def move_batch(batch: dict, device: torch.device) -> dict:
    result = {}
    for k, v in batch.items():
        if hasattr(v, "to"):
            result[k] = v.to(device)
        else:
            result[k] = v
    return result


def train_one_epoch(model, loader, optimizer, device, config) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    gamma = config.get("focal_gamma", 2.0)
    alpha = config.get("focal_alpha", 0.75)

    for batch in tqdm(loader, desc="  train", leave=False):
        batch = move_batch(batch, device)
        optimizer.zero_grad()
        logits = model(batch)
        loss = focal_loss(logits, batch["label"], gamma=gamma, alpha=alpha)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_epoch(model, loader, device, config) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    all_probas, all_labels = [], []
    total_loss = 0.0
    n_batches = 0
    gamma = config.get("focal_gamma", 2.0)
    alpha = config.get("focal_alpha", 0.75)

    for batch in loader:
        batch = move_batch(batch, device)
        logits = model(batch)
        loss = focal_loss(logits, batch["label"], gamma=gamma, alpha=alpha)
        total_loss += loss.item()
        n_batches += 1
        proba = torch.sigmoid(logits).cpu().numpy()
        all_probas.append(proba)
        all_labels.append(batch["label"].cpu().numpy())

    probas = np.concatenate(all_probas)
    labels = np.concatenate(all_labels)
    pr_auc = average_precision_score(labels, probas) if labels.sum() > 0 else 0.0
    return total_loss / max(n_batches, 1), probas, labels


# ── Ensemble training path ────────────────────────────────────────────────────

def train_ensemble(config: dict, results_dir: Path) -> None:
    from src.models.ensemble import DDIEnsemble, build_from_config

    print("Training ensemble meta-learner from OOF predictions...")
    model = build_from_config(config)
    stacked_probas, labels = model.load_oof_probas()

    if labels is None:
        raise RuntimeError("Could not load val_labels.npy from component models.")

    model.fit_meta_learner(stacked_probas, labels)

    # Evaluate on val set
    val_probas_meta = model.meta_learner.predict_proba(stacked_probas)[:, 1]
    pr_auc = average_precision_score(labels, val_probas_meta)
    print(f"Ensemble val PR-AUC: {pr_auc:.4f}")

    out_dir = results_dir / config["model_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(out_dir / "best.pt", epoch=0, metrics={"val_pr_auc": pr_auc})
    np.save(out_dir / "val_probas.npy", val_probas_meta)
    np.save(out_dir / "val_labels.npy", labels)
    print(f"Ensemble checkpoint saved → {out_dir / 'best.pt'}")


# ── Main training loop ────────────────────────────────────────────────────────

def train(config: dict) -> None:
    set_seeds(config.get("seed", 42))

    device_str = config.get("device", "cuda")
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print(f"Device: {device}")

    data_dir = Path(config["data_dir"])
    results_dir = Path(config["results_dir"])
    model_name = config["model_name"]
    model_type = config["model_type"]
    out_dir = results_dir / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "ensemble":
        train_ensemble(config, results_dir)
        return

    # Load data
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")

    from src.data.dataset import get_dataloader
    feature_dir = data_dir
    train_loader = get_dataloader(train_df, model_type, feature_dir, config, shuffle=True)
    val_loader = get_dataloader(val_df, model_type, feature_dir, config, shuffle=False)

    # Build model
    model = build_model(config).to(device)
    print(f"Model: {model.__class__.__name__} | Params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get("lr", 1e-3),
        weight_decay=config.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.get("t_max", 50),
    )

    patience = config.get("patience", 10)
    epochs = config.get("epochs", 100)
    freeze_epochs = config.get("freeze_epochs", 0)

    best_pr_auc = -1.0
    epochs_without_improvement = 0

    print(f"\nTraining {model_name} for up to {epochs} epochs (patience={patience})...")
    for epoch in range(1, epochs + 1):
        # Transformer: unfreeze encoder after freeze_epochs
        if model_type == "transformer" and hasattr(model, "set_encoder_frozen"):
            model.set_encoder_frozen(epoch <= freeze_epochs)

        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, config)
        val_loss, val_probas, val_labels = eval_epoch(model, val_loader, device, config)
        pr_auc = average_precision_score(val_labels, val_probas) if val_labels.sum() > 0 else 0.0
        scheduler.step()

        elapsed = time.time() - t0
        print(f"  Epoch {epoch:3d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_PR-AUC={pr_auc:.4f} | {elapsed:.1f}s")

        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            epochs_without_improvement = 0
            model.save_checkpoint(out_dir / "best.pt", epoch=epoch, metrics={"val_pr_auc": pr_auc})
            np.save(out_dir / "val_probas.npy", val_probas)
            np.save(out_dir / "val_labels.npy", val_labels)
            print(f"    ✓ New best val PR-AUC: {best_pr_auc:.4f} — checkpoint saved")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"  Early stopping after {epoch} epochs (no improvement for {patience} epochs).")
                break

    print(f"\nTraining complete. Best val PR-AUC: {best_pr_auc:.4f}")
    print(f"Checkpoint: {out_dir / 'best.pt'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DDI model")
    parser.add_argument("--config", required=True, help="Path to model config YAML")
    args = parser.parse_args()
    config = load_config(args.config)
    print(f"Config: {config}")
    train(config)


if __name__ == "__main__":
    main()
