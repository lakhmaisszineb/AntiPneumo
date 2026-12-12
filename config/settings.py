import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    kafka_bootstrap: str = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    num_clients: int = int(os.getenv("NUM_CLIENTS", "3"))
    federated_rounds: int = int(os.getenv("FEDERATED_ROUNDS", "5"))
    local_epochs: int = int(os.getenv("LOCAL_EPOCHS", "2"))
    batch_size: int = int(os.getenv("BATCH_SIZE", "16"))
    learning_rate: float = float(os.getenv("LEARNING_RATE", "0.001"))
    image_size: int = int(os.getenv("IMAGE_SIZE", "128"))
    model_path: str = os.getenv("MODEL_PATH", "models/global_model/final_global_model.pth")
    dataset_id: str = os.getenv("DATASET_ID", "mmenendezg/pneumonia_x_ray")
    distribution: str = os.getenv("DATA_DISTRIBUTION", "iid")
    seed: int = int(os.getenv("SEED", "42"))

settings = Settings()
