"""Train DrugInteractionGNN on labelled (drug_a, drug_b, severity) pairs."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(f"Training GNN: epochs={args.epochs} batch_size={args.batch_size} device={args.device} (TODO)")


if __name__ == "__main__":
    main()
