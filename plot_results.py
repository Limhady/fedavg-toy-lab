"""Plot training curves from the FedAvg experiment history."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot FedAvg accuracy curve.")
    parser.add_argument("--log_path", type=str, default="results/history.csv")
    parser.add_argument("--output", type=str, default="results/accuracy_curve.png")
    return parser.parse_args()


def read_history(log_path: str) -> tuple[list[int], list[float], list[float]]:
    rounds: list[int] = []
    losses: list[float] = []
    accuracies: list[float] = []

    with open(log_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rounds.append(int(row["round"]))
            losses.append(float(row["loss"]))
            accuracies.append(float(row["accuracy"]))

    return rounds, losses, accuracies


def main() -> None:
    args = parse_args()
    rounds, _, accuracies = read_history(args.log_path)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(rounds, accuracies, marker="o")
    plt.xlabel("Communication Round")
    plt.ylabel("Test Accuracy")
    plt.title("FedAvg Test Accuracy")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"Accuracy curve saved to: {args.output}")


if __name__ == "__main__":
    main()
