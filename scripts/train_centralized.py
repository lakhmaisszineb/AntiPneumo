import sys, json
sys.path.insert(0, "src")
from datasets import load_dataset
from torch.utils.data import DataLoader
from antipneumo.data.dataset import HuggingFaceXRayDataset
from antipneumo.cnn.model import init_model
from antipneumo.cnn.train import train_local, evaluate

if __name__ == "__main__":
    dataset = load_dataset("mmenendezg/pneumonia_x_ray")
    train = HuggingFaceXRayDataset(dataset["train"], ("NORMAL", "PNEUMONIA"))
    val_name = "validation" if "validation" in dataset else "valid"
    val = HuggingFaceXRayDataset(dataset[val_name], ("NORMAL", "PNEUMONIA"))
    train_loader = DataLoader(train, batch_size=16, shuffle=True)
    val_loader = DataLoader(val, batch_size=16)
    model, history, elapsed = train_local(init_model(), train_loader, val_loader, epochs=2)
    print(json.dumps({"history": history, "elapsed_seconds": elapsed}, indent=2))
