import json
from collections import Counter
from pathlib import Path
from datasets import load_dataset
from torch.utils.data import Dataset
from PIL import Image

from .preprocessing import get_transform

class HuggingFaceXRayDataset(Dataset):
    def __init__(self, hf_split, label_names, image_size=128):
        self.split = hf_split
        self.label_names = list(label_names)
        self.transform = get_transform(image_size)
    def __len__(self):
        return len(self.split)
    def __getitem__(self, index):
        row = self.split[index]
        image = row["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        label = int(row["label"])
        return self.transform(image.convert("RGB").convert("L")), label

def inspect_and_load(dataset_id="mmenendezg/pneumonia_x_ray"):
    dataset = load_dataset(dataset_id)
    print("Dataset features:", dataset["train"].features)
    print("Columns:", dataset["train"].column_names)
    print("Splits:", {name: len(split) for name, split in dataset.items()})
    first = dataset["train"][0]
    print("First row keys:", list(first.keys()))
    print("First image type:", type(first.get("image")).__name__)
    labels = dataset["train"].features["label"]
    names = getattr(labels, "names", None)
    print("Label names:", names)
    return dataset

def save_dataset_summary(dataset, output="data/processed/dataset_summary.json"):
    summary = {name: Counter(row["label"] for row in split) for name, split in dataset.items()}
    serializable = {name: {str(k): v for k, v in counts.items()} for name, counts in summary.items()}
    path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print(json.dumps(serializable, indent=2))
