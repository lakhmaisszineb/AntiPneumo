import sys, json
from pathlib import Path
sys.path.insert(0, "src")
from datasets import load_dataset
from antipneumo.data.partitioning import iid_partition, non_iid_partition

if __name__ == "__main__":
    dataset = load_dataset("mmenendezg/pneumonia_x_ray")
    print("Splits:", {k: len(v) for k, v in dataset.items()})
    print("Columns:", dataset["train"].column_names)
    train = dataset["train"]
    partitions = iid_partition(range(len(train)), 3, 42)
    with open("data/processed/dataset_summary.json", "w") as f:
        f.write(json.dumps({k: len(v) for k, v in dataset.items()}, indent=2))
    root = Path("data/splits")
    for i, indices in enumerate(partitions, 1):
        target = root / f"client_{i}"
        target.mkdir(parents=True, exist_ok=True)
        (target / "indices.json").write_text(json.dumps(indices), encoding="utf-8")
    print("IID partitions written to data/splits/client_*/indices.json")
