import torch
from torch.utils.data import TensorDataset, DataLoader
from antipneumo.cnn.model import init_model
from antipneumo.cnn.train import train_local


def test_weighted_local_training_runs():
    dataset = TensorDataset(torch.randn(8, 1, 128, 128), torch.tensor([0, 1] * 4))
    loader = DataLoader(dataset, batch_size=4)
    model, history, elapsed = train_local(init_model(), loader, loader, epochs=1,
                                          lr=0.001, class_weights=[2.0, 1.0])
    assert model is not None
    assert history[0]["train_loss"] >= 0
    assert elapsed >= 0
