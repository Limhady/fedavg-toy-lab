"""A small logistic regression model implemented with NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ModelParams:
    """Trainable parameters of the logistic regression model."""

    weights: np.ndarray
    bias: float


class LogisticRegressionModel:
    """Binary logistic regression with manual gradient descent."""

    def __init__(self, num_features: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(loc=0.0, scale=0.01, size=num_features)
        self.bias = 0.0

    def get_params(self) -> ModelParams:
        return ModelParams(weights=self.weights.copy(), bias=float(self.bias))

    def set_params(self, params: ModelParams) -> None:
        self.weights = params.weights.copy()
        self.bias = float(params.bias)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = x @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-logits))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x) >= 0.5).astype(int)

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        prob = np.clip(self.predict_proba(x), 1e-8, 1.0 - 1e-8)
        return float(-np.mean(y * np.log(prob) + (1.0 - y) * np.log(1.0 - prob)))

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(x) == y))

    def gradients(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
        prob = self.predict_proba(x)
        error = prob - y
        grad_w = x.T @ error / len(x)
        grad_b = float(np.mean(error))
        return grad_w, grad_b

    def train_one_epoch(self, x: np.ndarray, y: np.ndarray, learning_rate: float) -> None:
        grad_w, grad_b = self.gradients(x, y)
        self.weights -= learning_rate * grad_w
        self.bias -= learning_rate * grad_b
