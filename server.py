"""Federated server simulation for FedAvg."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from client import ClientUpdate
from model import LogisticRegressionModel, ModelParams


class FedAvgServer:
    """A simple server that maintains and aggregates the global model."""

    def __init__(self, num_features: int, seed: int):
        self.global_model = LogisticRegressionModel(num_features=num_features, seed=seed)

    def get_global_params(self) -> ModelParams:
        return self.global_model.get_params()

    def aggregate(self, updates: Iterable[ClientUpdate]) -> ModelParams:
        """Weighted average of client model parameters."""

        updates = list(updates)
        if not updates:
            raise ValueError("No client updates received")

        total_samples = sum(update.num_samples for update in updates)
        avg_weights = np.zeros_like(updates[0].params.weights)
        avg_bias = 0.0

        for update in updates:
            weight = update.num_samples / total_samples
            avg_weights += weight * update.params.weights
            avg_bias += weight * update.params.bias

        new_params = ModelParams(weights=avg_weights, bias=avg_bias)
        self.global_model.set_params(new_params)
        return new_params

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> tuple[float, float]:
        loss = self.global_model.loss(x_test, y_test)
        acc = self.global_model.accuracy(x_test, y_test)
        return loss, acc
