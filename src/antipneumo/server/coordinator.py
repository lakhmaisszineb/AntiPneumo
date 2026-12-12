import json, logging, time, uuid
from pathlib import Path
from ..cnn.model import init_model, state_dict_cpu
from ..server.aggregation import fedavg

log = logging.getLogger(__name__)

class FederatedCoordinator:
    def __init__(self, clients, rounds=5, expected_clients=None, checkpoint_dir="models/global_model", run_id=None, global_model=None):
        self.clients = clients
        self.rounds = rounds
        self.expected_clients = expected_clients or {client.client_id for client in clients}
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.global_model = global_model or init_model()
        self.history = []
        self.run_id = run_id or str(uuid.uuid4())

    def run(self, epochs=2, lr=0.001, kafka=None, class_weights=None, optimizer_name="adam", client_fraction=1.0, seed=42, on_round=None, stop_requested=None):
        import random
        rng = random.Random(seed)
        for round_id in range(1, self.rounds + 1):
            if stop_requested and stop_requested():
                break
            round_started = time.monotonic()
            count = max(1, min(len(self.clients), round(round(client_fraction * len(self.clients), 8))))
            selected = sorted(rng.sample(self.clients, count), key=lambda item: item.client_id)
            expected = {client.client_id for client in selected}
            updates = []
            log.info("Starting federated round %s", round_id)
            for client in selected:
                update = client.train(self.global_model, round_id, epochs, lr, class_weights, self.run_id, optimizer_name)
                updates.append(update)
                if kafka:
                    kafka.publish_update(update)
            update_ids = {u["client_id"] for u in updates}
            if update_ids != expected:
                raise RuntimeError(f"Incomplete round {round_id}: expected {expected}, got {update_ids}")
            if any(u["round_id"] != round_id for u in updates):
                raise RuntimeError("Client update round mismatch")
            aggregation_started = time.monotonic()
            aggregated = fedavg(updates)
            aggregation_seconds = time.monotonic() - aggregation_started
            self.global_model.load_state_dict(aggregated)
            checkpoint = self.checkpoint_dir / f"global_round_{round_id}.pth"
            torch_save = {"round_id": round_id, "model_version": round_id, "state_dict": aggregated,
                          "training_history": self.history}
            import torch
            torch.save(torch_save, checkpoint)
            log.info("FedAvg completed for round %s; checkpoint saved", round_id)
            entry = {"run_id": self.run_id, "round_id": round_id,
                     "client_metrics": {u["client_id"]: {**u["training_metrics"], "num_samples": u["num_samples"], "training_seconds": u["elapsed_seconds"], "participated": True} for u in updates},
                     "aggregation_seconds": aggregation_seconds,
                     "round_training_seconds": time.monotonic() - round_started - aggregation_seconds}
            if on_round:
                entry.update(on_round(self.global_model, round_id, entry) or {})
            self.history.append(entry)
            if stop_requested and stop_requested():
                break
        final = self.checkpoint_dir / "final_global_model.pth"
        import torch
        torch.save({"round_id": self.rounds, "model_version": self.rounds,
                    "state_dict": self.global_model.state_dict(), "training_history": self.history}, final)
        (self.checkpoint_dir / "training_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        log.info("Final global model saved to %s", final)
        return self.global_model, self.history

    def run_kafka(self, epochs=2, lr=0.001, bootstrap="localhost:9092", timeout=120, class_weights=None):
        from ..kafka.producer import KafkaProducer
        producer = KafkaProducer(bootstrap)
        try:
            return self._run_kafka(producer, epochs, lr, bootstrap, timeout, class_weights)
        finally:
            producer.close()

    def _run_kafka(self, producer, epochs=2, lr=0.001, bootstrap="localhost:9092", timeout=120, class_weights=None):
        import time
        import torch
        from ..kafka.consumer import KafkaConsumer
        from ..kafka.serialization import encode_model_message, decode_model_message, json_payload, validate_model_metadata

        for round_id in range(1, self.rounds + 1):
            global_payload = {"run_id": self.run_id, "round_id": round_id, "model_version": round_id,
                              "sender": "coordinator", "timestamp": time.time()}
            producer.produce("global-model", "coordinator", encode_model_message(global_payload, state_dict_cpu(self.global_model)))
            producer.flush()

            updates_consumer = KafkaConsumer(["model-updates"], bootstrap,
                                             group=f"antipneumo-coordinator-r{round_id}-{int(time.time())}")
            updates = {}
            seen = set()
            deadline = time.monotonic() + timeout

            for client in self.clients:
                global_consumer = KafkaConsumer(["global-model"], bootstrap,
                                                group=f"{client.client_id}-r{round_id}-{int(time.time())}")
                global_deadline = time.monotonic() + timeout
                received = None
                while time.monotonic() < global_deadline:
                    message = global_consumer.poll(1.0)
                    if message is None:
                        continue
                    if message.error():
                        log.warning("Global-model consumer error: %s", message.error())
                        continue
                    try:
                        metadata, state_dict = decode_model_message(message.value())
                        validate_model_metadata(metadata, expected_run_id=self.run_id,
                                                expected_round_id=round_id)
                        received = state_dict
                        break
                    except Exception as exc:
                        log.warning("Ignoring invalid global-model message: %s", exc)
                global_consumer.close()
                if received is None:
                    raise TimeoutError(f"Client {client.client_id} did not receive round {round_id} global model")

                self.global_model.load_state_dict(received)
                update = client.train(self.global_model, round_id, epochs, lr, class_weights, self.run_id)
                producer.produce("model-updates", client.client_id,
                                 encode_model_message(update, update["state_dict"]))

                metric_payload = {"run_id": self.run_id, "client_id": client.client_id, "round_id": round_id,
                                  "epoch": epochs, "timestamp": time.time()}
                metric_payload.update(update["training_metrics"])
                producer.produce("training-metrics", client.client_id, json_payload(metric_payload))
                producer.flush()

            while time.monotonic() < deadline:
                message = updates_consumer.poll(1.0)
                if message is None:
                    continue
                if message.error():
                    log.warning("Model-updates consumer error: %s", message.error())
                    continue
                try:
                    metadata, state_dict = decode_model_message(message.value())
                    validate_model_metadata(metadata, expected_run_id=self.run_id,
                                            expected_round_id=round_id, require_client=True)
                    client_id = metadata["client_id"]
                    if client_id not in self.expected_clients:
                        log.warning("Ignoring unknown client update: %s", client_id)
                        continue
                    if client_id in seen:
                        log.warning("Ignoring duplicate update from %s round %s", client_id, round_id)
                        continue
                    num_samples = int(metadata.get("num_samples", 0))
                    if num_samples <= 0:
                        log.warning("Ignoring update with invalid sample count from %s", client_id)
                        continue
                    update = {**metadata, "state_dict": state_dict}
                    updates[client_id] = update
                    seen.add(client_id)
                except Exception as exc:
                    log.warning("Ignoring invalid model update: %s", exc)

                if len(updates) == len(self.expected_clients):
                    break

            updates_consumer.close()
            missing = self.expected_clients - set(updates)
            if missing:
                raise TimeoutError(f"Incomplete round {round_id}; missing clients: {sorted(missing)}")

            aggregated = fedavg(list(updates.values()))
            self.global_model.load_state_dict(aggregated)

            checkpoint = self.checkpoint_dir / f"global_round_{round_id}.pth"
            torch.save({"round_id": round_id, "model_version": round_id,
                        "state_dict": aggregated, "training_history": self.history}, checkpoint)

            redistributed = {"run_id": self.run_id, "round_id": round_id, "model_version": round_id,
                             "sender": "coordinator", "timestamp": time.time()}
            producer.produce("global-model", "coordinator", encode_model_message(redistributed, aggregated))
            producer.flush()

            round_entry = {"run_id": self.run_id, "round_id": round_id,
                           "client_metrics": {u["client_id"]: u["training_metrics"] for u in updates.values()}}
            self.history.append(round_entry)
            log.info("FedAvg completed for Kafka round %s; checkpoint saved", round_id)

        final = self.checkpoint_dir / "final_global_model.pth"
        torch.save({"round_id": self.rounds, "model_version": self.rounds,
                    "state_dict": self.global_model.state_dict(), "training_history": self.history}, final)
        (self.checkpoint_dir / "training_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        producer.flush()
        log.info("Final Kafka global model saved to %s", final)
        return self.global_model, self.history
