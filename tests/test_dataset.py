from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from antipneumo.data.preprocessing import get_transform, validate_image
from antipneumo.data.partitioning import iid_partition, non_iid_partition

def test_preprocessing(tmp_path):
    path = tmp_path / "xray.png"
    Image.new("RGB", (200, 100)).save(path)
    tensor = get_transform(128)(Image.open(path).convert("L"))
    assert tensor.shape == (1,128,128)
    assert validate_image(path)

def test_iid_partition():
    parts = iid_partition(range(100), 3, 42)
    assert sum(map(len, parts)) == 100
    assert all(len(part) >= 33 for part in parts)
