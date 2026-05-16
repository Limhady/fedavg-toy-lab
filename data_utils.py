"""Dataset generation and client data partition utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class ClientDataset:
    """A local dataset owned by one simulated federated client."""

    client_id: int
    x: np.ndarray
    y: np.ndarray


def build_binary_classification_data(
    num_samples: int,
    num_features: int,
    test_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate and normalize a simple binary classification dataset."""

    x, y = make_classification(
        n_samples=num_samples,
        n_features=num_features,
        n_informative=max(2, num_features // 2),
        n_redundant=max(1, num_features // 5),
        n_classes=2,
        class_sep=1.2,
        random_state=seed,
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    return x_train, x_test, y_train.astype(float), y_test.astype(float)


def split_iid(
    x: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    seed: int,
) -> List[ClientDataset]:
    """Split training data into roughly equal IID shards."""

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x))
    shards = np.array_split(indices, num_clients)

    return [
        ClientDataset(client_id=i, x=x[idx], y=y[idx])
        for i, idx in enumerate(shards)
    ]


def split_noniid(
    x: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    seed: int,
) -> List[ClientDataset]:
    """Create a simple label-skew Non-IID partition.

    The data is sorted by label and then split into shards. Each client tends to
    receive data dominated by one class, making the federated task harder.
    """

    rng = np.random.default_rng(seed)
    sorted_indices = np.argsort(y)
    shards = np.array_split(sorted_indices, num_clients)

    # Shuffle samples inside each client while preserving label skew.
    clients: List[ClientDataset] = []
    for i, idx in enumerate(shards):
        shuffled_idx = rng.permutation(idx)
        clients.append(ClientDataset(client_id=i, x=x[shuffled_idx], y=y[shuffled_idx]))
    return clients


def build_client_datasets(
    x_train: np.ndarray,
    y_train: np.ndarray,
    num_clients: int,
    partition: str,
    seed: int,
) -> List[ClientDataset]:
    """Build client datasets according to the selected partition strategy."""

    if num_clients < 2:
        raise ValueError("num_clients must be at least 2")

    if partition == "iid":
        return split_iid(x_train, y_train, num_clients, seed)
    if partition == "noniid":
        return split_noniid(x_train, y_train, num_clients, seed)
    raise ValueError(f"Unsupported partition strategy: {partition}")
