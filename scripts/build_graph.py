"""Load curated VN drug interaction CSV into Neo4j knowledge graph."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    print(f"Building graph from {args.source} (TODO: implement)")


if __name__ == "__main__":
    main()
