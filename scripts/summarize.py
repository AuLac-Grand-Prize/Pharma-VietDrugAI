"""
Aggregate all per-model metrics.json files into leaderboard.csv.

Sorts by PR-AUC descending. Marks models that pass all three gates:
  - HS Recall >= 0.85
  - FNR <= 0.15
  - P95 Latency <= 100 ms

Usage:
    PYTHONPATH=. python scripts/summarize.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("experiments/results")
OUTPUT_CSV = Path("leaderboard.csv")

METRIC_COLS = [
    "model_name",
    "pr_auc",
    "hs_recall",
    "hs_precision",
    "fnr",
    "p95_latency_ms",
    "passes_hs_recall_gate",
    "passes_fnr_gate",
    "passes_latency_gate",
    "passes_all_gates",
]

HS_RECALL_GATE = 0.85
FNR_GATE = 0.15
LATENCY_GATE_MS = 100.0


def load_metrics() -> list[dict]:
    rows = []
    for metrics_file in sorted(RESULTS_DIR.glob("*/metrics.json")):
        with open(metrics_file) as f:
            m = json.load(f)

        # Compute gate passes (may be missing if latency.py hasn't run)
        m.setdefault("passes_hs_recall_gate", m.get("hs_recall", 0) >= HS_RECALL_GATE)
        m.setdefault("passes_fnr_gate", m.get("fnr", 1) <= FNR_GATE)
        m.setdefault("passes_latency_gate", m.get("p95_latency_ms", float("inf")) <= LATENCY_GATE_MS)
        m["passes_all_gates"] = (
            m["passes_hs_recall_gate"] and m["passes_fnr_gate"] and m["passes_latency_gate"]
        )
        rows.append(m)
    return rows


def main() -> None:
    rows = load_metrics()
    if not rows:
        print(f"No metrics found in {RESULTS_DIR}. Run train.py + evaluate.py + latency.py first.")
        return

    df = pd.DataFrame(rows)

    # Keep only known metric columns that exist
    cols = [c for c in METRIC_COLS if c in df.columns]
    df = df[cols].sort_values("pr_auc", ascending=False).reset_index(drop=True)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nLeaderboard saved → {OUTPUT_CSV}")
    print(f"\n{'='*70}")
    print(df.to_string(index=True, float_format="{:.4f}".format))
    print(f"{'='*70}")

    # Identify winner
    gate_passers = df[df.get("passes_all_gates", pd.Series([False] * len(df)))]
    if len(gate_passers) > 0:
        winner = gate_passers.iloc[0]
        print(f"\nWINNER: {winner['model_name']} (PR-AUC={winner['pr_auc']:.4f}, passes all gates)")
    else:
        best = df.iloc[0]
        print(f"\nNo model passes all gates. Best PR-AUC: {best['model_name']} ({best['pr_auc']:.4f})")


if __name__ == "__main__":
    main()
