import json, sys, time
sys.path.insert(0, "src")
from datasets import load_dataset
from torch.utils.data import DataLoader
from antipneumo.data.dataset import HuggingFaceXRayDataset
from antipneumo.data.partitioning import iid_partition
from antipneumo.cnn.model import init_model
from antipneumo.cnn.train import train_local
from antipneumo.clients.client import FederatedClient
from antipneumo.server.coordinator import FederatedCoordinator
from antipneumo.evaluation.evaluate import evaluate_model


def evaluate(name, model, test_loader, results):
    metrics = evaluate_model(model, test_loader)
    results[name] = metrics


if __name__ == "__main__":
    dataset = load_dataset("mmenendezg/pneumonia_x_ray")
    train = HuggingFaceXRayDataset(dataset["train"], ("NORMAL", "PNEUMONIA"))
    val = HuggingFaceXRayDataset(dataset["validation"], ("NORMAL", "PNEUMONIA"))
    test = HuggingFaceXRayDataset(dataset["test"], ("NORMAL", "PNEUMONIA"))
    train_loader = DataLoader(train, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=16, shuffle=False, num_workers=0)
    results = {"conditions": {"epochs": 1, "rounds": 1, "batch_size": 16, "image_size": 128,
                              "seed": 42, "test_used_once_per_mode": True}, "methods": {}, "learning_curves": {}}

    started = time.time()
    centralized, central_history, _ = train_local(init_model(), train_loader, val_loader, epochs=1, lr=0.001)
    evaluate("centralized", centralized, test_loader, results["methods"])
    results["learning_curves"]["centralized"] = central_history
    results["methods"]["centralized"]["training_time_seconds"] = time.time() - started

    partitions = iid_partition(range(len(train)), 3, 42)
    local_models = {}
    for i, indices in enumerate(partitions, 1):
        client = FederatedClient(f"client_{i}", train, indices, val, batch_size=16)
        started = time.time()
        model, history, elapsed = train_local(init_model(), client.train_loader, client.val_loader, epochs=1, lr=0.001)
        local_models[f"client_{i}"] = model
        evaluate(f"local_client_{i}", model, test_loader, results["methods"])
        results["methods"][f"local_client_{i}"]["training_time_seconds"] = elapsed
        results["learning_curves"][f"local_client_{i}"] = history

    clients = [FederatedClient(f"client_{i}", train, indices, val, batch_size=16)
               for i, indices in enumerate(partitions, 1)]
    coordinator = FederatedCoordinator(clients, rounds=1)
    started = time.time()
    federated, history = coordinator.run(epochs=1, lr=0.001)
    evaluate("federated", federated, test_loader, results["methods"])
    results["methods"]["federated"]["training_time_seconds"] = time.time() - started
    results["learning_curves"]["federated"] = history

    with open("data/processed/comparison_results.json", "w", encoding="utf-8") as output:
        json.dump(results, output, indent=2)
    print(json.dumps(results, indent=2))
