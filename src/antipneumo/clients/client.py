import logging
from torch.utils.data import Subset, DataLoader
from ..cnn.train import train_local
from ..cnn.model import state_dict_cpu

log = logging.getLogger(__name__)

class FederatedClient:
    def __init__(self, client_id, dataset, indices, val_dataset=None, batch_size=16, seed=42, name=None, local_epochs=None):
        self.client_id = client_id
        self.name = name or client_id
        self.local_epochs = local_epochs
        self.num_samples = len(indices)
        self.train_indices = list(indices)
        self.train_dataset = Subset(dataset, indices)
        self.val_dataset = val_dataset
        self.train_loader = DataLoader(self.train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0) if val_dataset is not None else None

    def train(self, model, round_id, epochs=2, lr=0.001, class_weights=None, run_id=None, optimizer_name="adam"):
        log.info("Client %s starting round %s on %s samples", self.client_id, round_id, len(self.train_dataset))
        local_model, history, elapsed = train_local(model, self.train_loader, self.val_loader, self.local_epochs or epochs, lr, class_weights, optimizer_name)
        update = {"client_id": self.client_id, "round_id": round_id,
                  "num_samples": len(self.train_dataset), "model_version": round_id,
                  "training_metrics": history[-1] if history else {}, "elapsed_seconds": elapsed,
                  "state_dict": state_dict_cpu(local_model), "run_id": run_id}
        log.info("Client %s completed round %s", self.client_id, round_id)
        return update
