from PIL import Image
import torch
from torchvision import transforms

get_transform = lambda image_size=128: transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

def validate_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False
