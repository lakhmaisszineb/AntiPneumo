import sys, json, logging, os, argparse
sys.path.insert(0, "src")
from datasets import load_dataset
from torch.utils.data import DataLoader
from antipneumo.data.dataset import HuggingFaceXRayDataset
from antipneumo.data.partitioning import iid_partition
from antipneumo.clients.client import FederatedClient
from antipneumo.server.coordinator import FederatedCoordinator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AntiPneumo federated learning")
    parser.add_argument("--rounds", type=int, default=int(os.getenv("FEDERATED_ROUNDS", os.getenv("ROUNDS", "5"))))
    parser.add_argument("--epochs", type=int, default=int(os.getenv("LOCAL_EPOCHS", os.getenv("EPOCHS", "2"))))
    parser.add_argument("--lr", type=float, default=float(os.getenv("LEARNING_RATE", os.getenv("LR", "0.001"))))
    parser.add_argument("--distribution", choices=("iid", "non-iid"), default=os.getenv("DATA_DISTRIBUTION", "iid"))
    parser.add_argument("--kafka", action="store_true", help="Exchange global and local models through Kafka")
    parser.add_argument("--timeout", type=float, default=float(os.getenv("KAFKA_UPDATE_TIMEOUT", "120")))
    parser.add_argument("--class-balanced", action="store_true", help="Use inverse-frequency class weights in local training")
    args = parser.parse_args()
    if args.rounds < 1 or args.epochs < 1 or args.lr <= 0:
        raise SystemExit("--rounds and --epochs must be positive, and --lr must be greater than zero")

    dataset = load_dataset("mmenendezg/pneumonia_x_ray")
    train_data = HuggingFaceXRayDataset(dataset["train"], ("NORMAL", "PNEUMONIA"))
    split_names = set(dataset.keys())
    val_name = "validation" if "validation" in split_names else ("valid" if "valid" in split_names else None)
    if val_name is None:
        raise RuntimeError("The Hugging Face dataset has no separate validation split")
    val_data = HuggingFaceXRayDataset(dataset[val_name], ("NORMAL", "PNEUMONIA"))
    if args.distribution == "iid":
        partitions = iid_partition(range(len(train_data)), 3, 42)
    else:
        from antipneumo.data.partitioning import non_iid_partition
        partitions = non_iid_partition(dataset["train"], 3, 42)
    label_counts = {int(row["label"]): 0 for row in dataset["train"]}
    for row in dataset["train"]:
        label_counts[int(row["label"])] += 1
    class_weights = None
    if args.class_balanced:
        total = sum(label_counts.values())
        class_weights = [total / (2 * label_counts[i]) for i in sorted(label_counts)]
    clients = [FederatedClient(f"client_{i}", train_data, indices, val_data, batch_size=16)
               for i, indices in enumerate(partitions, 1)]
    coordinator = FederatedCoordinator(clients, rounds=args.rounds)
    if args.kafka:
        model, history = coordinator.run_kafka(epochs=args.epochs, lr=args.lr,
                                               bootstrap=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
                                               timeout=args.timeout, class_weights=class_weights)
    else:
        model, history = coordinator.run(epochs=args.epochs, lr=args.lr, class_weights=class_weights)
    print(json.dumps(history, indent=2))
