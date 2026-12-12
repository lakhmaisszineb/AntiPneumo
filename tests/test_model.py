import torch
from antipneumo.cnn.model import PneumoniaCNN

def test_model_forward_and_shape():
    model = PneumoniaCNN()
    output = model(torch.randn(2, 1, 128, 128))
    assert output.shape == (2, 2)

def test_model_serialization(tmp_path):
    model = PneumoniaCNN()
    path = tmp_path / "model.pth"
    torch.save(model.state_dict(), path)
    restored = PneumoniaCNN()
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    assert restored(torch.randn(1,1,128,128)).shape == (1,2)
