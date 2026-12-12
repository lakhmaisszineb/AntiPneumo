import torch
from torch.utils.data import TensorDataset, DataLoader
from antipneumo.clients.client import FederatedClient
from antipneumo.server.coordinator import FederatedCoordinator

def test_complete_one_federated_round(tmp_path):
    data = TensorDataset(torch.randn(8,1,128,128), torch.tensor([0,1]*4))
    clients = [FederatedClient(f"client_{i}", data, list(range(i*0,8)), batch_size=4) for i in range(1,4)]
    coordinator = FederatedCoordinator(clients, rounds=1, checkpoint_dir=str(tmp_path))
    model, history = coordinator.run(epochs=1, lr=0.001)
    assert len(history) == 1
    assert (tmp_path / "final_global_model.pth").exists()
