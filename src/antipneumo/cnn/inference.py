from PIL import Image
import torch
from torchvision import transforms

preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

def predict(model, image: Image.Image, classes=("NORMAL", "PNEUMONIA")):
    model.eval()
    tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        index = int(probabilities.argmax().item())
    return {"class": classes[index], "confidence": float(probabilities[index].item()), "probabilities": {c: float(p) for c, p in zip(classes, probabilities.tolist())}}
