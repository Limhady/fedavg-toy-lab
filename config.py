"""Default experiment configuration for the FedAvg toy lab."""

DEFAULT_CONFIG = {
    "seed": 42,
    "num_samples": 2000,
    "num_features": 20,
    "num_clients": 5,
    "rounds": 20,
    "local_epochs": 3,
    "learning_rate": 0.1,
    "partition": "iid",
    "test_size": 0.2,
    "log_path": "results/history.csv",
}
