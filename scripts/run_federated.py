import sys, json, logging, os
sys.path.insert(0, "src")
from datasets import load_dataset
from torch.utils.data import DataLoader
from antipneumo.data.dataset import HuggingFaceXRayDataset
from antipneumo.data.partitioning import iid_partition
from antipneumo.clients.client import FederatedClient
from antipneumo.server.coordinator import FederatedCoordinator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

if __name__ == "__main__":
    dataset = load_dataset("mmenendezg/pneumonia_x_ray")
    train_data = HuggingFaceXRayDataset(dataset["train"], ("NORMAL", "PNEUMONIA"))
    split_names = set(dataset.keys())
    val_name = "validation" if "validation" in split_names else ("valid" if "valid" in split_names else None)
    test_name = "test" if "test" in split_names else None
    if val_name is None:
        raise RuntimeError("The Hugging Face dataset has no separate validation split")
    val_data = HuggingFaceXRayDataset(dataset[val_name], ("NORMAL", "PNEUMONIA"))
    partitions = iid_partition(range(len(train_data)), 3, 42)
    clients = [FederatedClient(f"client_{i}", train_data, indices, val_data, batch_size=16)
               for i, indices in enumerate(partitions, 1)]
    rounds = int(os.environ.get("ROUNDS", 5))
    epochs = int(os.environ.get("EPOCHS", 2))
    lr = float(os.environ.get("LR", 0.001))
    coordinator = FederatedCoordinator(clients, rounds=int(os.getenv("FEDERATED_ROUNDS", "1")))
    model, history = coordinator.run(epochs=int(os.getenv("LOCAL_EPOCHS", "1")), lr=float(os.getenv("LEARNING_RATE", "0.001")))
    print(json.dumps(history, indent=2))
