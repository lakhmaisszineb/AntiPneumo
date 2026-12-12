from fastapi import UploadFile, File, HTTPException
from PIL import Image
import io
from pathlib import Path
from ...cnn.model import PneumoniaCNN
from ...cnn.inference import predict
from ...cnn.configuration import ArchitectureConfig, build_model
from ...experiments.orchestration import ROOT, ACTIVE_MODEL_FILE

MAX_IMAGE_BYTES = 10 * 1024 * 1024

class PredictionStore:
    model = None
    model_path = None

store = PredictionStore()

def selected_model_path():
    try:
        selection = __import__('json').loads(ACTIVE_MODEL_FILE.read_text(encoding="utf-8"))
        candidate = (ROOT / selection["artifact"]).resolve()
        if ROOT in candidate.parents and candidate.is_file():
            return str(candidate)
    except (OSError, KeyError, ValueError):
        pass
    return str(ROOT / "models/global_model/final_global_model.pth")


def load_model(path=None):
    import torch
    path = str(Path(path or selected_model_path()).resolve())
    if store.model is None or store.model_path != path:
        if not __import__('pathlib').Path(path).exists():
            return None
        payload = torch.load(path, map_location="cpu", weights_only=True)
        architecture = payload.get("architecture")
        model = build_model(ArchitectureConfig.model_validate(architecture)) if architecture else PneumoniaCNN()
        model.load_state_dict(payload["state_dict"])
        model.eval()
        store.model = model
        store.model_path = path
    return store.model

async def predict_upload(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(400, "Only JPEG, PNG, or WebP images are supported")
    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB")
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Unreadable image")
    model = load_model()
    if model is None:
        raise HTTPException(503, "Final global model is not trained or saved")
    classes = getattr(getattr(model, "config", None), "classes", ("NORMAL", "PNEUMONIA"))
    result = predict(model, image, classes=classes)
    return {"class_name": result["class"], "confidence": result["confidence"], "probabilities": result["probabilities"]}
