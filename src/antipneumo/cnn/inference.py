from PIL import Image
import torch
from ..data.preprocessing import get_transform

preprocess = get_transform(128)

def predict(model, image: Image.Image, classes=("NORMAL", "PNEUMONIA")):
    model.eval()
    model_config = getattr(model, "config", None)
    image_size = model_config.image_size if model_config else 128
    if model_config:
        classes = model_config.classes
    tensor = (preprocess if image_size == 128 else get_transform(image_size))(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        index = int(probabilities.argmax().item())
    return {"class": classes[index], "confidence": float(probabilities[index].item()), "probabilities": {c: float(p) for c, p in zip(classes, probabilities.tolist())}}
