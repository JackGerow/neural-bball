"""Fit position prototypes and one checkpoint per player."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuralbball.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train player models on chances before a date.")
    parser.add_argument("--before", required=True, help="Exclusive cutoff, YYYY-MM-DD. Games on this day are not used.")
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    train(before=args.before, epochs=args.epochs)


if __name__ == "__main__":
    main()
