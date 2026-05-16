"""Command-line entry point for running the FedAvg toy experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict

from client import FedAvgClient
from config import DEFAULT_CONFIG
from data_utils import build_binary_classification_data, build_client_datasets
from server import FedAvgServer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a toy FedAvg experiment.")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument("--num_samples", type=int, default=DEFAULT_CONFIG["num_samples"])
    parser.add_argument("--num_features", type=int, default=DEFAULT_CONFIG["num_features"])
    parser.add_argument("--num_clients", type=int, default=DEFAULT_CONFIG["num_clients"])
    parser.add_argument("--rounds", type=int, default=DEFAULT_CONFIG["rounds"])
    parser.add_argument("--local_epochs", type=int, default=DEFAULT_CONFIG["local_epochs"])
    parser.add_argument("--learning_rate", type=float, default=DEFAULT_CONFIG["learning_rate"])
    parser.add_argument("--partition", choices=["iid", "noniid"], default=DEFAULT_CONFIG["partition"])
    parser.add_argument("--test_size", type=float, default=DEFAULT_CONFIG["test_size"])
    parser.add_argument("--log_path", type=str, default=DEFAULT_CONFIG["log_path"])
    return parser.parse_args()


def write_history(log_path: str, rows: list[Dict[str, float]]) -> None:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["round", "loss", "accuracy", "mean_local_loss"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    x_train, x_test, y_train, y_test = build_binary_classification_data(
        num_samples=args.num_samples,
        num_features=args.num_features,
        test_size=args.test_size,
        seed=args.seed,
    )

    client_datasets = build_client_datasets(
        x_train=x_train,
        y_train=y_train,
        num_clients=args.num_clients,
        partition=args.partition,
        seed=args.seed,
    )

    clients = [
        FedAvgClient(dataset=dataset, num_features=args.num_features, seed=args.seed)
        for dataset in client_datasets
    ]
    server = FedAvgServer(num_features=args.num_features, seed=args.seed)

    history: list[Dict[str, float]] = []

    for round_idx in range(1, args.rounds + 1):
        global_params = server.get_global_params()
        updates = [
            client.fit(
                global_params=global_params,
                local_epochs=args.local_epochs,
                learning_rate=args.learning_rate,
            )
            for client in clients
        ]

        server.aggregate(updates)
        loss, accuracy = server.evaluate(x_test, y_test)
        mean_local_loss = sum(update.local_loss for update in updates) / len(updates)

        history.append(
            {
                "round": round_idx,
                "loss": loss,
                "accuracy": accuracy,
                "mean_local_loss": mean_local_loss,
            }
        )
        print(
            f"Round {round_idx:03d} | "
            f"loss={loss:.4f} | "
            f"accuracy={accuracy:.4f} | "
            f"mean_local_loss={mean_local_loss:.4f}"
        )

    write_history(args.log_path, history)
    print(f"\nTraining history saved to: {args.log_path}")


if __name__ == "__main__":
    main()
