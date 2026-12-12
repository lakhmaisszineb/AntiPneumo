import json, logging, time
from pathlib import Path
from ..cnn.model import init_model
from ..server.aggregation import fedavg

log = logging.getLogger(__name__)

class FederatedCoordinator:
    def __init__(self, clients, rounds=5, expected_clients=None, checkpoint_dir="models/global_model"):
        self.clients = clients
        self.rounds = rounds
        self.expected_clients = expected_clients or {client.client_id for client in clients}
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.global_model = init_model()
        self.history = []

    def run(self, epochs=2, lr=0.001, kafka=None):
        for round_id in range(1, self.rounds + 1):
            updates = []
            log.info("Starting federated round %s", round_id)
            for client in self.clients:
                update = client.train(self.global_model, round_id, epochs, lr)
                updates.append(update)
                if kafka:
                    kafka.publish_update(update)
            update_ids = {u["client_id"] for u in updates}
            if update_ids != self.expected_clients:
                raise RuntimeError(f"Incomplete round {round_id}: got {update_ids}")
            if any(u["round_id"] != round_id for u in updates):
                raise RuntimeError("Client update round mismatch")
            aggregated = fedavg(updates)
            self.global_model.load_state_dict(aggregated)
            checkpoint = self.checkpoint_dir / f"global_round_{round_id}.pth"
            torch_save = {"round_id": round_id, "model_version": round_id, "state_dict": aggregated,
                          "training_history": self.history}
            import torch
            torch.save(torch_save, checkpoint)
            log.info("FedAvg completed for round %s; checkpoint saved", round_id)
            self.history.append({"round_id": round_id,
                                 "client_metrics": {u["client_id"]: u["training_metrics"] for u in updates}})
        final = self.checkpoint_dir / "final_global_model.pth"
        import torch
        torch.save({"round_id": self.rounds, "model_version": self.rounds,
                    "state_dict": self.global_model.state_dict(), "training_history": self.history}, final)
        (self.checkpoint_dir / "training_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        log.info("Final global model saved to %s", final)
        return self.global_model, self.history
