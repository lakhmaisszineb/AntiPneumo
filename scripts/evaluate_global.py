import json, sys
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
sys.path.insert(0, "src")
from antipneumo.cnn.model import PneumoniaCNN
from antipneumo.data.dataset import HuggingFaceXRayDataset
from antipneumo.evaluation.evaluate import evaluate_model, save_evaluation

if __name__ == "__main__":
    dataset = load_dataset("mmenendezg/pneumonia_x_ray")
    test = HuggingFaceXRayDataset(dataset["test"], ("NORMAL", "PNEUMONIA"))
    loader = DataLoader(test, batch_size=16, shuffle=False)
    model = PneumoniaCNN()
    payload = torch.load("models/global_model/final_global_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"])
    results = evaluate_model(model, loader)
    save_evaluation({"federated_one_round_real_dataset": results})
    print(json.dumps(results, indent=2))
