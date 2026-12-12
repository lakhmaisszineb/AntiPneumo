import argparse
from pathlib import Path
import torch
from PIL import Image
from antipneumo.cnn.model import PneumoniaCNN
from antipneumo.cnn.configuration import ArchitectureConfig, build_model
from antipneumo.cnn.inference import predict

parser = argparse.ArgumentParser(description="Offline AntiPneumo pneumonia inference")
parser.add_argument("--image", required=True, help="Path to a chest X-ray image")
parser.add_argument("--model", default="models/global_model/final_global_model.pth")
args = parser.parse_args()

if not Path(args.model).exists():
    raise SystemExit(f"Model not found: {args.model}")
payload = torch.load(args.model, map_location="cpu", weights_only=True)
architecture = payload.get("architecture")
model = build_model(ArchitectureConfig.model_validate(architecture)) if architecture else PneumoniaCNN()
model.load_state_dict(payload["state_dict"])
result = predict(model, Image.open(args.image).convert("RGB"))
print(result)
