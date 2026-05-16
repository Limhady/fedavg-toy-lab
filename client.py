"""Federated client simulation."""

from __future__ import annotations

from dataclasses import dataclass

from data_utils import ClientDataset
from model import LogisticRegressionModel, ModelParams


@dataclass
class ClientUpdate:
    """Local model update returned by a client."""

    client_id: int
    num_samples: int
    params: ModelParams
    local_loss: float


class FedAvgClient:
    """A simulated client that trains on its local dataset."""

    def __init__(self, dataset: ClientDataset, num_features: int, seed: int):
        self.dataset = dataset
        self.model = LogisticRegressionModel(num_features=num_features, seed=seed + dataset.client_id)

    def fit(
        self,
        global_params: ModelParams,
        local_epochs: int,
        learning_rate: float,
    ) -> ClientUpdate:
        """Train local model initialized from the global parameters."""

        self.model.set_params(global_params)
        for _ in range(local_epochs):
            self.model.train_one_epoch(self.dataset.x, self.dataset.y, learning_rate)

        return ClientUpdate(
            client_id=self.dataset.client_id,
            num_samples=len(self.dataset.x),
            params=self.model.get_params(),
            local_loss=self.model.loss(self.dataset.x, self.dataset.y),
        )
