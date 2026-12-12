from fastapi import UploadFile, File, HTTPException
from PIL import Image
import io
from ...cnn.model import PneumoniaCNN
from ...cnn.inference import predict

MAX_IMAGE_BYTES = 10 * 1024 * 1024

class PredictionStore:
    model = None

store = PredictionStore()

def load_model(path="models/global_model/final_global_model.pth"):
    import torch
    if store.model is None:
        model = PneumoniaCNN()
        if not __import__('pathlib').Path(path).exists():
            return None
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        store.model = model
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
    result = predict(model, image)
    return {"class_name": result["class"], "confidence": result["confidence"], "probabilities": result["probabilities"]}
